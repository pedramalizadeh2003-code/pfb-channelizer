-- =============================================================================
-- Standalone Synthesizable 64-Channel Critically Decimated PFB+FFT Channelizer
-- VHDL-2008, IEEE numeric_std only, zero vendor IP.
--
-- Architecture (Phase 1):
--   - M = 64 channels, P = 8 taps/phase (L = 512 prototype taps), D = 64
--   - Input  : signed 16-bit complex IQ (Q1.15), packed [15:0]=I, [31:16]=Q
--   - PFB    : 64-phase delay line (8 taps/phase), parallel 8-tap MAC per phase
--              using Q2.14 scaled coeffs (g = 64 * h), rounded half-to-even and
--              saturated to signed 18-bit Q3.15, written into FFT buffer in
--              bit-reversed order.
--   - FFT    : four-lane iterative radix-2 DIT FFT (6 stages x 10 cycles), Q1.15 forward twiddles exp(-j2pi k/64),
--              per-stage >> 1 scaling with round-half-to-even and sat18.
--   - Output : natural FFT bin order (ch_idx = 0..63), sat16 signed Q1.15,
--              packed [15:0]=I, [31:16]=Q, tlast='1' on ch_idx=63.
--   - Bin map: 0..31 -> +k*fs/64; 32 -> -fs/2; 33..63 -> (k-64)*fs/64.
--   - Flow   : AXI-Stream-style ready/valid. When tvalid='1' and tready='0',
--              output data, ch_idx, and tlast remain strictly stable.
--   - Reset  : Synchronous active-high rst clears delay lines, frame phase, and
--              output state. Any partial frame in progress is discarded.
--   - Timing : Overlapped capture, FFT and drain. One accepted sample and
--              one output bin per clock in steady state without stalls.
-- =============================================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

library work;
use work.channelizer_pkg.all;
use work.dsp_math_pkg.all;

entity pfb_channelizer_64 is
    port (
        clk               : in  std_logic;
        rst               : in  std_logic;

        -- Input streaming interface (ready/valid, sc16: [15:0]=I, [31:16]=Q)
        s_axis_tdata      : in  std_logic_vector(2 * C_IN_WIDTH - 1 downto 0);
        s_axis_tvalid     : in  std_logic;
        s_axis_tready     : out std_logic;

        -- Output streaming interface (ready/valid, sc16 + channel metadata)
        m_axis_tdata      : out std_logic_vector(2 * C_OUT_WIDTH - 1 downto 0);
        m_axis_ch_idx     : out std_logic_vector(C_LOG2_CHANNELS - 1 downto 0);
        m_axis_tlast      : out std_logic;
        m_axis_tvalid     : out std_logic;
        m_axis_tready     : in  std_logic;

        -- High after C_WARMUP_FRAMES full frames have been emitted since reset
        frame_warmup_done : out std_logic
    );
end entity pfb_channelizer_64;

architecture rtl of pfb_channelizer_64 is

    constant C_FFT_LANES : positive := 4;
    type t_fft_state is (FFT_IDLE, FFT_RUN, FFT_DONE);
    signal fft_state : t_fft_state := FFT_IDLE;
    signal recv_full : std_logic := '0';
    signal out_full  : std_logic := '0';

    -- Polyphase delay line storage: index = q * C_TAPS_PER_PHASE + p
    -- Stores x[(m - p) * M + q]
    type t_hist_array is array (0 to C_TOTAL_TAPS - 1) of t_in_sample;
    signal hist_i : t_hist_array := (others => (others => '0'));
    signal hist_q : t_hist_array := (others => (others => '0'));

    -- FFT working buffer (64 complex signed 18-bit samples)
    type t_fft_array is array (0 to C_NUM_CHANNELS - 1) of t_fft_sample;
    signal fft_re : t_fft_array := (others => (others => '0'));
    signal fft_im : t_fft_array := (others => (others => '0'));

    signal recv_re, recv_im : t_fft_array;
    signal out_re, out_im   : t_fft_array;
    signal input_ready      : std_logic;

    -- Counters
    signal phase_cnt   : natural range 0 to C_NUM_CHANNELS - 1 := 0;
    signal fft_stage   : natural range 0 to C_LOG2_CHANNELS - 1 := 0;
    signal out_ch_cnt  : natural range 0 to C_NUM_CHANNELS - 1 := 0;
    signal frame_cnt   : natural range 0 to C_WARMUP_FRAMES := 0;

    type t_fir_products is array (0 to C_TAPS_PER_PHASE - 1) of
        signed(C_IN_WIDTH + C_COEFF_WIDTH - 1 downto 0);
    signal fir_products_i, fir_products_q : t_fir_products;
    signal fir_valid : std_logic := '0';
    signal fir_bin : natural range 0 to C_NUM_CHANNELS - 1 := 0;

    -- Pairwise additions keep the FIR reduction shallow after the product bank.
    function fir_sum(taps : t_fir_products) return t_pfb_acc is
        type t_sum_tree is array (1 to 2 * C_TAPS_PER_PHASE - 1) of t_pfb_acc;
        variable tree : t_sum_tree;
    begin
        for tap in taps'range loop
            tree(C_TAPS_PER_PHASE + tap) := resize(taps(tap), C_PFB_ACC_WIDTH);
        end loop;
        for node in C_TAPS_PER_PHASE - 1 downto 1 loop
            tree(node) := tree(2 * node) + tree(2 * node + 1);
        end loop;
        return tree(1);
    end function;

    subtype t_address is natural range 0 to C_NUM_CHANNELS - 1;
    subtype t_tw_index is natural range 0 to C_HALF_CHANNELS - 1;
    subtype t_complex_product is signed(C_FFT_MULT_WIDTH - 1 downto 0);
    type t_operand is record
        a, b : t_address;
        ar, ai, br, bi : t_fft_sample;
        wr, wi : t_twiddle;
    end record;
    type t_product is record
        a, b : t_address;
        ar, ai : t_fft_sample;
        tr, ti : t_complex_product;
    end record;
    type t_operand_lanes is array (0 to C_FFT_LANES - 1) of t_operand;
    type t_product_lanes is array (0 to C_FFT_LANES - 1) of t_product;
    signal operands : t_operand_lanes;
    signal products : t_product_lanes;
    signal operand_valid, product_valid : std_logic := '0';
    constant C_ISSUES : positive := C_HALF_CHANNELS / C_FFT_LANES;
    signal stage_cycle : natural range 0 to C_ISSUES + 1 := 0;

    -- Decode fixed powers of two as bit selection instead of variable division.
    procedure decode_butterfly(stage : in natural; butterfly : in t_tw_index;
                               a, b : out t_address; tw : out t_tw_index) is
    begin
        a := 0;
        b := 0;
        tw := 0;
        for level in 0 to C_LOG2_CHANNELS - 1 loop
            if stage = level then
                a := (butterfly / (2 ** level)) * (2 ** (level + 1))
                     + butterfly mod (2 ** level);
                b := a + 2 ** level;
                tw := (butterfly mod (2 ** level)) * (2 ** (C_LOG2_CHANNELS - 1 - level));
            end if;
        end loop;
    end procedure;

    -- Helper: pack saturated 16-bit signed complex FFT bin into sc16 std_logic_vector
    function pack_fft_bin(re_v : t_fft_sample; im_v : t_fft_sample) return std_logic_vector is
        variable oi : t_out_sample;
        variable oq : t_out_sample;
        variable v  : std_logic_vector(2 * C_OUT_WIDTH - 1 downto 0);
    begin
        oi := sat_signed(re_v, C_OUT_WIDTH);
        oq := sat_signed(im_v, C_OUT_WIDTH);
        v(C_OUT_WIDTH - 1 downto 0)                   := std_logic_vector(oi);
        v(2 * C_OUT_WIDTH - 1 downto C_OUT_WIDTH)     := std_logic_vector(oq);
        return v;
    end function;

begin

    -- A full input bank stalls the source until the FFT takes ownership.
    input_ready       <= '1' when (recv_full = '0' or fft_state = FFT_IDLE) and rst = '0' else '0';
    s_axis_tready     <= input_ready;
    m_axis_tdata      <= pack_fft_bin(out_re(out_ch_cnt), out_im(out_ch_cnt))
                         when out_full = '1' else (others => '0');
    m_axis_ch_idx     <= std_logic_vector(to_unsigned(out_ch_cnt, C_LOG2_CHANNELS));
    m_axis_tlast      <= '1' when out_full = '1' and out_ch_cnt = C_NUM_CHANNELS - 1 else '0';
    m_axis_tvalid     <= out_full when rst = '0' else '0';
    frame_warmup_done <= '1' when frame_cnt >= C_WARMUP_FRAMES else '0';

    p_main : process(clk)
        -- Polyphase FIR locals
        variable in_i_v     : t_in_sample;
        variable in_q_v     : t_in_sample;
        variable h_base     : natural;
        variable tap_val_i  : t_in_sample;
        variable tap_val_q  : t_in_sample;
        variable coeff_v    : t_coeff;
        variable fir_i_result, fir_q_result : t_fft_sample;

        -- FFT radix-2 DIT butterfly locals
        variable idx_a, idx_b : t_address;
        variable tw_idx       : t_tw_index;
        variable ar, ai       : t_fft_sample;
        variable op           : t_operand;
        variable result      : t_product;
        variable tr_rnd     : signed(C_FFT_MULT_WIDTH downto 0);
        variable ti_rnd     : signed(C_FFT_MULT_WIDTH downto 0);
        variable sum_r      : signed(C_FFT_MULT_WIDTH + 1 downto 0);
        variable sum_i      : signed(C_FFT_MULT_WIDTH + 1 downto 0);
        variable diff_r     : signed(C_FFT_MULT_WIDTH + 1 downto 0);
        variable diff_i     : signed(C_FFT_MULT_WIDTH + 1 downto 0);
    begin
        if rising_edge(clk) then
            if rst = '1' then
                fft_state   <= FFT_IDLE;
                fir_valid   <= '0';
                recv_full   <= '0';
                out_full    <= '0';
                hist_i      <= (others => (others => '0'));
                hist_q      <= (others => (others => '0'));
                fft_re      <= (others => (others => '0'));
                fft_im      <= (others => (others => '0'));
                phase_cnt   <= 0;
                fft_stage   <= 0;
                stage_cycle   <= 0;
                operand_valid <= '0';
                product_valid <= '0';
                out_ch_cnt  <= 0;
                frame_cnt   <= 0;
            else
                fir_valid <= '0';
                if fir_valid = '1' then
                    fir_i_result := sat_signed(
                        round_shift_right_even(fir_sum(fir_products_i), C_COEFF_FRAC), C_FFT_WIDTH);
                    fir_q_result := sat_signed(
                        round_shift_right_even(fir_sum(fir_products_q), C_COEFF_FRAC), C_FFT_WIDTH);
                    recv_re(fir_bin) <= fir_i_result;
                    recv_im(fir_bin) <= fir_q_result;
                else
                    fir_i_result := (others => '0');
                    fir_q_result := (others => '0');
                end if;

                if input_ready = '1' and s_axis_tvalid = '1' then
                    in_i_v := signed(s_axis_tdata(C_IN_WIDTH - 1 downto 0));
                    in_q_v := signed(s_axis_tdata(2 * C_IN_WIDTH - 1 downto C_IN_WIDTH));
                    h_base := phase_cnt * C_TAPS_PER_PHASE;

                    -- Shift the delay line and latch all eight products.
                    for p in C_TAPS_PER_PHASE - 1 downto 0 loop
                        if p = 0 then
                            tap_val_i := in_i_v;
                            tap_val_q := in_q_v;
                        else
                            tap_val_i := hist_i(h_base + p - 1);
                            tap_val_q := hist_q(h_base + p - 1);
                        end if;
                        hist_i(h_base + p) <= tap_val_i;
                        hist_q(h_base + p) <= tap_val_q;

                        coeff_v := to_signed(
                            C_PROTO_COEFFS(p * C_NUM_CHANNELS + (C_NUM_CHANNELS - 1 - phase_cnt)),
                            C_COEFF_WIDTH
                        );
                        fir_products_i(p) <= tap_val_i * coeff_v;
                        fir_products_q(p) <= tap_val_q * coeff_v;
                    end loop;
                    fir_valid <= '1';
                    fir_bin <= bit_reverse(phase_cnt, C_LOG2_CHANNELS);

                    if phase_cnt = C_NUM_CHANNELS - 1 then
                        phase_cnt <= 0;
                        recv_full <= '1';
                    else
                        phase_cnt <= phase_cnt + 1;
                    end if;
                end if;

                case fft_state is
                    when FFT_IDLE =>
                        if recv_full = '1' then
                            fft_re <= recv_re;
                            fft_im <= recv_im;
                            -- If the frame is taken immediately, forward the
                            -- last FIR result on the same edge it reaches the bank.
                            if fir_valid = '1' then
                                fft_re(C_NUM_CHANNELS - 1) <= fir_i_result;
                                fft_im(C_NUM_CHANNELS - 1) <= fir_q_result;
                            end if;
                            recv_full <= '0';
                            fft_stage <= 0;
                            stage_cycle <= 0;
                            fft_state <= FFT_RUN;
                        end if;

                    when FFT_RUN =>
                        -- Eight four-butterfly issues and two drain cycles.
                        -- All writes commit before the next radix-2 stage reads.
                        operand_valid <= '0';
                        product_valid <= operand_valid;
                        for lane in 0 to C_FFT_LANES - 1 loop
                            if stage_cycle < C_ISSUES then
                                decode_butterfly(fft_stage, stage_cycle * C_FFT_LANES + lane,
                                                 idx_a, idx_b, tw_idx);
                                operands(lane) <= (
                                    idx_a, idx_b,
                                    fft_re(idx_a), fft_im(idx_a), fft_re(idx_b), fft_im(idx_b),
                                    to_signed(C_TWIDDLE_RE(tw_idx), C_TW_WIDTH),
                                    to_signed(C_TWIDDLE_IM(tw_idx), C_TW_WIDTH)
                                );
                                operand_valid <= '1';
                            end if;
                            if operand_valid = '1' then
                                op := operands(lane);
                                products(lane) <= (
                                    op.a, op.b, op.ar, op.ai,
                                    resize(op.br * op.wr, C_FFT_MULT_WIDTH) -
                                    resize(op.bi * op.wi, C_FFT_MULT_WIDTH),
                                    resize(op.br * op.wi, C_FFT_MULT_WIDTH) +
                                    resize(op.bi * op.wr, C_FFT_MULT_WIDTH)
                                );
                            end if;
                            if product_valid = '1' then
                                result := products(lane);
                                idx_a := result.a;
                                idx_b := result.b;
                                ar := result.ar;
                                ai := result.ai;
                                tr_rnd := round_shift_right_even(result.tr, C_TW_FRAC);
                                ti_rnd := round_shift_right_even(result.ti, C_TW_FRAC);

                                -- Butterfly add/sub with per-stage >> 1 scaling and sat18
                                sum_r  := resize(ar, C_FFT_MULT_WIDTH + 2) + resize(tr_rnd, C_FFT_MULT_WIDTH + 2);
                                sum_i  := resize(ai, C_FFT_MULT_WIDTH + 2) + resize(ti_rnd, C_FFT_MULT_WIDTH + 2);
                                diff_r := resize(ar, C_FFT_MULT_WIDTH + 2) - resize(tr_rnd, C_FFT_MULT_WIDTH + 2);
                                diff_i := resize(ai, C_FFT_MULT_WIDTH + 2) - resize(ti_rnd, C_FFT_MULT_WIDTH + 2);

                                fft_re(idx_a) <= sat_signed(round_shift_right_even(sum_r,  C_FFT_STAGE_SHFT), C_FFT_WIDTH);
                                fft_im(idx_a) <= sat_signed(round_shift_right_even(sum_i,  C_FFT_STAGE_SHFT), C_FFT_WIDTH);
                                fft_re(idx_b) <= sat_signed(round_shift_right_even(diff_r, C_FFT_STAGE_SHFT), C_FFT_WIDTH);
                                fft_im(idx_b) <= sat_signed(round_shift_right_even(diff_i, C_FFT_STAGE_SHFT), C_FFT_WIDTH);
                            end if;
                        end loop;

                        if stage_cycle = C_ISSUES + 1 then
                            stage_cycle <= 0;
                            if fft_stage = C_LOG2_CHANNELS - 1 then
                                fft_state <= FFT_DONE;
                            else
                                fft_stage <= fft_stage + 1;
                            end if;
                        else
                            stage_cycle <= stage_cycle + 1;
                        end if;

                    when FFT_DONE =>
                        null;
                end case;

                if out_full = '1' and m_axis_tready = '1' then
                    if out_ch_cnt = C_NUM_CHANNELS - 1 then
                        out_full <= '0';
                        out_ch_cnt <= 0;
                        if frame_cnt < C_WARMUP_FRAMES then
                            frame_cnt <= frame_cnt + 1;
                        end if;
                    else
                        out_ch_cnt <= out_ch_cnt + 1;
                    end if;
                end if;

                -- Refill on the last-bin handshake to avoid an output bubble.
                if fft_state = FFT_DONE and
                   (out_full = '0' or (out_ch_cnt = C_NUM_CHANNELS - 1 and m_axis_tready = '1')) then
                    out_re <= fft_re;
                    out_im <= fft_im;
                    out_full <= '1';
                    fft_state <= FFT_IDLE;
                end if;
            end if;
        end if;
    end process p_main;

end architecture rtl;
