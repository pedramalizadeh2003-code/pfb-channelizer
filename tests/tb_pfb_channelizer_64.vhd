-- =============================================================================
-- Self-Checking VHDL-2008 Testbench for pfb_channelizer_64
-- Checks:
--   1. Bit-exact match of I, Q, ch_idx, tlast, output order, and count vs
--      Python fixed-point model across all scenarios in tb_manifest.txt.
--   2. Saturation boundary, rounding-tie stress, zero, impulse, pos/neg/Nyquist/
--      boundary tones, multi-tone, and fixed-seed random IQ.
--   3. Random input gaps (s_axis_tvalid bubbles), random output backpressure
--      (m_axis_tready stalls), and 120-cycle long output stall.
--   4. Output stability assertion: while m_axis_tvalid='1' and m_axis_tready='0',
--      m_axis_tdata, m_axis_ch_idx, m_axis_tlast, and m_axis_tvalid MUST remain
--      strictly unchanged on every clock cycle.
--   5. Mid-frame synchronous reset: injects 37 partial samples, asserts rst,
--      verifies incomplete frame is discarded and warm-up resets, then verifies
--      bit-exact recovery on subsequent full scenario.
--   6. Measures exact cycle timing on back-to-back continuous scenario:
--      first_in -> first_out latency, last_in -> first_out latency, frame period,
--      and effective cycles/sample.
--   7. Verifies frame_warmup_done transitions after C_WARMUP_FRAMES emitted frames.
-- =============================================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

library std;
use std.textio.all;

library work;
use work.channelizer_pkg.all;

entity tb_pfb_channelizer_64 is
    generic (
        G_VEC_DIR : string := "vectors"
    );
end entity tb_pfb_channelizer_64;

architecture sim of tb_pfb_channelizer_64 is

    constant C_CLK_PERIOD : time := 10 ns;

    signal clk               : std_logic := '0';
    signal rst               : std_logic := '1';
    signal s_axis_tdata      : std_logic_vector(2 * C_IN_WIDTH - 1 downto 0) := (others => '0');
    signal s_axis_tvalid     : std_logic := '0';
    signal s_axis_tready     : std_logic;
    signal m_axis_tdata      : std_logic_vector(2 * C_OUT_WIDTH - 1 downto 0);
    signal m_axis_ch_idx     : std_logic_vector(C_LOG2_CHANNELS - 1 downto 0);
    signal m_axis_tlast      : std_logic;
    signal m_axis_tvalid     : std_logic;
    signal m_axis_tready     : std_logic := '1';
    signal frame_warmup_done : std_logic;

    signal sim_done          : boolean := false;

    -- Deterministic 32-bit LFSR for pseudo-random valid/ready stress
    function lfsr_next(state : std_logic_vector(31 downto 0)) return std_logic_vector is
        variable fb : std_logic;
    begin
        fb := state(31) xor state(21) xor state(1) xor state(0);
        return state(30 downto 0) & fb;
    end function;

    function pack_iq(i_val : integer; q_val : integer) return std_logic_vector is
        variable v : std_logic_vector(2 * C_IN_WIDTH - 1 downto 0);
    begin
        v(C_IN_WIDTH - 1 downto 0)                 := std_logic_vector(to_signed(i_val, C_IN_WIDTH));
        v(2 * C_IN_WIDTH - 1 downto C_IN_WIDTH)    := std_logic_vector(to_signed(q_val, C_IN_WIDTH));
        return v;
    end function;

begin

    -- Clock generator
    p_clk : process
    begin
        while not sim_done loop
            clk <= '0';
            wait for C_CLK_PERIOD / 2;
            clk <= '1';
            wait for C_CLK_PERIOD / 2;
        end loop;
        wait;
    end process p_clk;

    -- Device Under Test
    u_dut : entity work.pfb_channelizer_64
        port map (
            clk               => clk,
            rst               => rst,
            s_axis_tdata      => s_axis_tdata,
            s_axis_tvalid     => s_axis_tvalid,
            s_axis_tready     => s_axis_tready,
            m_axis_tdata      => m_axis_tdata,
            m_axis_ch_idx     => m_axis_ch_idx,
            m_axis_tlast      => m_axis_tlast,
            m_axis_tvalid     => m_axis_tvalid,
            m_axis_tready     => m_axis_tready,
            frame_warmup_done => frame_warmup_done
        );

    -- Main self-checking stimulus & scoreboard process
    p_test : process
        file manifest_f   : text;
        variable l_man    : line;
        variable l_out    : line;
        variable n_scen   : integer;
        variable sc_name  : string(1 to 64);
        variable name_len : natural;
        variable ch_c     : character;
        variable n_in     : integer;
        variable n_exp    : integer;

        file in_f         : text;
        file exp_f        : text;
        variable l_in     : line;
        variable l_exp    : line;

        type t_int_arr is array (natural range <>) of integer;
        variable total_out_checked : natural := 0;
        variable total_stall_holds : natural := 0;
        variable total_errors      : natural := 0;

        -- Per-scenario working buffers (max 2048 samples per scenario)
        constant C_MAX_SAMPLES : natural := 2048;
        variable in_i_buf  : t_int_arr(0 to C_MAX_SAMPLES - 1);
        variable in_q_buf  : t_int_arr(0 to C_MAX_SAMPLES - 1);
        variable exp_i_buf : t_int_arr(0 to C_MAX_SAMPLES - 1);
        variable exp_q_buf : t_int_arr(0 to C_MAX_SAMPLES - 1);
        variable exp_c_buf : t_int_arr(0 to C_MAX_SAMPLES - 1);
        variable exp_l_buf : t_int_arr(0 to C_MAX_SAMPLES - 1);

        variable in_idx        : natural;
        variable out_idx       : natural;
        variable frames_done   : natural;
        variable cyc           : natural;
        variable in_valid_drv  : std_logic;
        variable out_ready_drv : std_logic;
        variable lfsr          : std_logic_vector(31 downto 0) := x"ACE1_2026";
        variable stall_active  : boolean;
        variable hold_data     : std_logic_vector(2 * C_OUT_WIDTH - 1 downto 0);
        variable hold_ch       : std_logic_vector(C_LOG2_CHANNELS - 1 downto 0);
        variable hold_last     : std_logic;
        variable long_stall_rem : natural;
        variable long_stall_done : boolean;
        variable use_random_flow : boolean;
        variable use_long_stall  : boolean;
        variable measure_timing  : boolean;
        variable check_continuous : boolean;
        variable saw_input_stall : boolean;
        variable inject_reset    : boolean;

        variable got_i, got_q, got_ch, got_last : integer;
        variable f0_first_in_cyc  : integer := -1;
        variable f0_last_in_cyc   : integer := -1;
        variable f0_first_out_cyc : integer := -1;
        variable f1_first_in_cyc  : integer := -1;
        variable f1_first_out_cyc : integer := -1;
        variable f0_last_out_cyc  : integer := -1;

        variable fstatus : file_open_status;

        procedure do_reset(cycles : positive) is
        begin
            rst           <= '1';
            s_axis_tvalid <= '0';
            s_axis_tdata  <= (others => '0');
            m_axis_tready <= '1';
            for r in 1 to cycles loop
                wait until rising_edge(clk);
            end loop;
            rst <= '0';
            wait until rising_edge(clk);
        end procedure;

        procedure read_token(variable ln : inout line; result : out string; length_out : out natural) is
            variable c : character;
            variable ok : boolean;
            variable idx : natural := 0;
        begin
            for i in result'range loop
                result(i) := ' ';
            end loop;
            -- Skip leading spaces
            loop
                read(ln, c, ok);
                exit when (not ok) or (c /= ' ' and c /= HT);
            end loop;
            if ok and c /= ' ' and c /= HT then
                idx := 1;
                result(idx) := c;
                loop
                    read(ln, c, ok);
                    exit when (not ok) or (c = ' ' or c = HT);
                    idx := idx + 1;
                    result(idx) := c;
                end loop;
            end if;
            length_out := idx;
        end procedure;

    begin
        file_open(fstatus, manifest_f, G_VEC_DIR & "/tb_manifest.txt", read_mode);
        assert fstatus = open_ok
            report "Failed to open manifest: " & G_VEC_DIR & "/tb_manifest.txt"
            severity failure;

        readline(manifest_f, l_man);
        read(l_man, n_scen);

        for sc in 0 to n_scen - 1 loop
            readline(manifest_f, l_man);
            read_token(l_man, sc_name, name_len);
            read(l_man, n_in);
            read(l_man, n_exp);

            assert n_in <= C_MAX_SAMPLES and n_exp <= C_MAX_SAMPLES
                report "Scenario exceeds C_MAX_SAMPLES"
                severity failure;

            -- Load input vectors
            file_open(fstatus, in_f, G_VEC_DIR & "/" & sc_name(1 to name_len) & "_in.txt", read_mode);
            assert fstatus = open_ok
                report "Failed to open input file for " & sc_name(1 to name_len)
                severity failure;
            for idx in 0 to n_in - 1 loop
                readline(in_f, l_in);
                read(l_in, in_i_buf(idx));
                read(l_in, in_q_buf(idx));
            end loop;
            file_close(in_f);

            -- Load expected outputs
            file_open(fstatus, exp_f, G_VEC_DIR & "/" & sc_name(1 to name_len) & "_exp.txt", read_mode);
            assert fstatus = open_ok
                report "Failed to open expected file for " & sc_name(1 to name_len)
                severity failure;
            for idx in 0 to n_exp - 1 loop
                readline(exp_f, l_exp);
                read(l_exp, exp_i_buf(idx));
                read(l_exp, exp_q_buf(idx));
                read(l_exp, exp_c_buf(idx));
                read(l_exp, exp_l_buf(idx));
            end loop;
            file_close(exp_f);

            -- Assign test mode per scenario
            check_continuous := (sc = 0) or (sc = 2); -- zero and nonzero tone
            saw_input_stall := false;
            measure_timing  := (sc = 0);  -- zero scenario: pure back-to-back cycle timing
            use_random_flow := (sc mod 3 = 1) or (sc = 10);
            use_long_stall  := (sc = 6) or (sc = 8); -- multitone & saturation_stress
            inject_reset    := (sc = n_scen - 1);    -- post_reset_bin23

            -- Reset cleanly before each scenario
            do_reset(4);

            -- Optional mid-frame reset check BEFORE final scenario
            if inject_reset then
                -- Send 37 valid samples (incomplete frame!), then reset for 3 cycles
                for p_idx in 0 to 36 loop
                    s_axis_tdata  <= pack_iq(32767 - p_idx * 100, -16384 + p_idx * 50);
                    s_axis_tvalid <= '1';
                    m_axis_tready <= '1';
                    wait until rising_edge(clk);
                    assert s_axis_tready = '1'
                        report "Expected ready='1' during partial frame before mid-frame reset"
                        severity failure;
                    assert m_axis_tvalid = '0'
                        report "Unexpected valid output during partial frame before reset"
                        severity failure;
                end loop;

                -- Keep valid asserted across reset edges to exercise input masking.
                rst <= '1';
                for r in 1 to 3 loop
                    wait until rising_edge(clk);
                    assert s_axis_tready = '0'
                        report "Input ready asserted during reset with pending input"
                        severity failure;
                    assert m_axis_tvalid = '0'
                        report "Output valid stayed high during reset"
                        severity failure;
                    assert frame_warmup_done = '0'
                        report "frame_warmup_done stayed high during reset"
                        severity failure;
                end loop;
                s_axis_tvalid <= '0';
                rst <= '0';
                wait until rising_edge(clk);
                assert m_axis_tvalid = '0'
                    report "Spurious output immediately after mid-frame reset"
                    severity failure;
                assert frame_warmup_done = '0'
                    report "frame_warmup_done did not reset after mid-frame reset"
                    severity failure;
                write(l_out, string'("MID_FRAME_RESET_DISCARD=OK"));
                writeline(output, l_out);

                -- Drain bins 0..6, then stall bin 7 with valid still asserted.
                for sample_idx in 0 to C_NUM_CHANNELS - 1 loop
                    s_axis_tdata  <= pack_iq(12000, -5000);
                    s_axis_tvalid <= '1';
                    wait until rising_edge(clk);
                    assert s_axis_tready = '1'
                        report "Setup frame was not accepted before output reset"
                        severity failure;
                end loop;
                s_axis_tvalid <= '0';
                for bin_idx in 0 to 6 loop
                    wait until rising_edge(clk) and m_axis_tvalid = '1'
                        for 300 * C_CLK_PERIOD;
                    assert m_axis_tvalid = '1' and unsigned(m_axis_ch_idx) = bin_idx
                        report "Expected output bin before output reset"
                        severity failure;
                end loop;
                m_axis_tready <= '0';
                wait until rising_edge(clk);
                assert m_axis_tvalid = '1' and unsigned(m_axis_ch_idx) = 7
                    report "Expected pending bin 7 under backpressure"
                    severity failure;

                -- Make the sink ready again during reset. No old bin may transfer.
                rst <= '1';
                m_axis_tready <= '1';
                for reset_cycle in 1 to 3 loop
                    wait until rising_edge(clk);
                    assert m_axis_tvalid = '0' and s_axis_tready = '0'
                        report "Interface permitted a handshake during output reset"
                        severity failure;
                end loop;
                rst <= '0';
                wait until rising_edge(clk);
                assert m_axis_tvalid = '0' and s_axis_tready = '1'
                    and frame_warmup_done = '0'
                    report "Interface did not return to empty receive state"
                    severity failure;
                -- The following bit-exact scoreboard verifies the first fresh frame
                -- starts at bin zero and has no history from the discarded frame.
                write(l_out, string'("OUTPUT_RESET_DISCARD=OK"));
                writeline(output, l_out);

                -- Reset after the FFT has issued operations, before any output.
                for sample_idx in 0 to C_NUM_CHANNELS - 1 loop
                    s_axis_tdata <= pack_iq(15000, 3000);
                    s_axis_tvalid <= '1';
                    wait until rising_edge(clk);
                    assert s_axis_tready = '1' severity failure;
                end loop;
                s_axis_tvalid <= '0';
                for processing_cycle in 1 to 5 loop
                    wait until rising_edge(clk);
                    assert m_axis_tvalid = '0' severity failure;
                end loop;
                do_reset(2);
                -- The scoreboard below checks that no pre-reset result survives.
                write(l_out, string'("FFT_RESET_DISCARD=OK"));
                writeline(output, l_out);
            end if;

            -- Run scenario with handshake-only scoreboard and stall-stability checks
            in_idx          := 0;
            out_idx         := 0;
            frames_done     := 0;
            cyc             := 0;
            stall_active    := false;
            long_stall_rem  := 0;
            long_stall_done := false;
            in_valid_drv    := '0';
            out_ready_drv   := '1';

            -- Drive first sample before entering loop
            if in_idx < n_in then
                s_axis_tdata  <= pack_iq(in_i_buf(0), in_q_buf(0));
                s_axis_tvalid <= '1';
                in_valid_drv  := '1';
            else
                s_axis_tvalid <= '0';
                in_valid_drv  := '0';
            end if;
            m_axis_tready <= '1';
            out_ready_drv := '1';

            while out_idx < n_exp loop
                wait until rising_edge(clk);
                cyc := cyc + 1;

                -- Timeout protection
                assert cyc < 50000
                    report "Timeout in scenario " & sc_name(1 to name_len)
                        & " at in_idx=" & integer'image(in_idx)
                        & " out_idx=" & integer'image(out_idx)
                    severity failure;

                -- 1. Check output stability during previous stall cycle
                if stall_active then
                    if m_axis_tvalid /= '1' or
                       m_axis_tdata  /= hold_data or
                       m_axis_ch_idx /= hold_ch or
                       m_axis_tlast  /= hold_last then
                        total_errors := total_errors + 1;
                        assert false
                            report "STALL STABILITY VIOLATION in " & sc_name(1 to name_len)
                                & " at cycle " & integer'image(cyc)
                            severity failure;
                    end if;
                    total_stall_holds := total_stall_holds + 1;
                end if;

                if in_valid_drv = '1' and s_axis_tready = '0' then
                    saw_input_stall := true;
                end if;
                if check_continuous then
                    if in_valid_drv = '1' then
                        assert s_axis_tready = '1'
                            report "Input bubble with continuous traffic and ready sink"
                            severity failure;
                    end if;
                    if out_idx > 0 then
                        assert m_axis_tvalid = '1'
                            report "Output bubble after streaming started"
                            severity failure;
                    end if;
                end if;

                -- 2. Check INPUT handshake (s_axis_tvalid & s_axis_tready)
                if in_valid_drv = '1' and s_axis_tready = '1' then
                    if measure_timing then
                        if in_idx = 0 then
                            f0_first_in_cyc := cyc;
                        elsif in_idx = C_NUM_CHANNELS - 1 then
                            f0_last_in_cyc := cyc;
                        elsif in_idx = C_NUM_CHANNELS then
                            f1_first_in_cyc := cyc;
                        end if;
                    end if;
                    in_idx := in_idx + 1;
                end if;

                -- 3. Check OUTPUT handshake (m_axis_tvalid & m_axis_tready)
                if m_axis_tvalid = '1' and out_ready_drv = '1' then
                    if measure_timing then
                        if out_idx = 0 then
                            f0_first_out_cyc := cyc;
                        elsif out_idx = C_NUM_CHANNELS - 1 then
                            f0_last_out_cyc := cyc;
                        elsif out_idx = C_NUM_CHANNELS then
                            f1_first_out_cyc := cyc;
                        end if;
                    end if;

                    got_i    := to_integer(signed(m_axis_tdata(C_OUT_WIDTH - 1 downto 0)));
                    got_q    := to_integer(signed(m_axis_tdata(2 * C_OUT_WIDTH - 1 downto C_OUT_WIDTH)));
                    got_ch   := to_integer(unsigned(m_axis_ch_idx));
                    if m_axis_tlast = '1' then
                        got_last := 1;
                    else
                        got_last := 0;
                    end if;

                    if got_i /= exp_i_buf(out_idx) or
                       got_q /= exp_q_buf(out_idx) or
                       got_ch /= exp_c_buf(out_idx) or
                       got_last /= exp_l_buf(out_idx) then
                        total_errors := total_errors + 1;
                        assert false
                            report "MISMATCH in " & sc_name(1 to name_len)
                                & " out_idx=" & integer'image(out_idx)
                                & " got=(" & integer'image(got_i) & "," & integer'image(got_q)
                                & ",ch=" & integer'image(got_ch) & ",last=" & integer'image(got_last) & ")"
                                & " exp=(" & integer'image(exp_i_buf(out_idx)) & "," & integer'image(exp_q_buf(out_idx))
                                & ",ch=" & integer'image(exp_c_buf(out_idx)) & ",last=" & integer'image(exp_l_buf(out_idx)) & ")"
                            severity failure;
                    end if;

                    -- Check frame_warmup_done status before incrementing on last bin
                    if frames_done < C_WARMUP_FRAMES then
                        assert frame_warmup_done = '0'
                            report "frame_warmup_done asserted too early at frame " & integer'image(frames_done)
                            severity failure;
                    else
                        assert frame_warmup_done = '1'
                            report "frame_warmup_done not asserted after warm-up at frame " & integer'image(frames_done)
                            severity failure;
                    end if;

                    if got_last = 1 then
                        frames_done := frames_done + 1;
                    end if;

                    out_idx           := out_idx + 1;
                    total_out_checked := total_out_checked + 1;
                    stall_active      := false;
                elsif m_axis_tvalid = '1' and out_ready_drv = '0' then
                    -- Capture held values for next-cycle stability check
                    stall_active := true;
                    hold_data    := m_axis_tdata;
                    hold_ch      := m_axis_ch_idx;
                    hold_last    := m_axis_tlast;
                else
                    stall_active := false;
                end if;

                -- 4. Compute next cycle's input valid & data (MUST hold if previously valid & not ready!)
                lfsr := lfsr_next(lfsr);
                if in_valid_drv = '1' and s_axis_tready = '0' then
                    -- AXI-Stream rule: keep input valid and data stable until accepted
                    in_valid_drv := '1';
                elsif in_idx < n_in then
                    if use_random_flow and (lfsr(1 downto 0) = "00") then
                        in_valid_drv  := '0';
                        s_axis_tvalid <= '0';
                    else
                        in_valid_drv  := '1';
                        s_axis_tdata  <= pack_iq(in_i_buf(in_idx), in_q_buf(in_idx));
                        s_axis_tvalid <= '1';
                    end if;
                else
                    in_valid_drv  := '0';
                    s_axis_tvalid <= '0';
                end if;

                -- 5. Compute next cycle's output ready (random backpressure / long stall)
                if use_long_stall and (not long_stall_done) and (out_idx = 20) and (m_axis_tvalid = '1') then
                    long_stall_done := true;
                    long_stall_rem  := 120;
                end if;

                if long_stall_rem > 0 then
                    out_ready_drv  := '0';
                    long_stall_rem := long_stall_rem - 1;
                elsif use_random_flow then
                    -- ~35% stall probability
                    if lfsr(4 downto 3) = "00" or lfsr(5) = '0' then
                        out_ready_drv := '0';
                    else
                        out_ready_drv := '1';
                    end if;
                else
                    out_ready_drv := '1';
                end if;
                m_axis_tready <= out_ready_drv;
            end loop;

            if use_long_stall then
                assert long_stall_done and saw_input_stall
                    report "Long output stall did not propagate backpressure to the source"
                    severity failure;
            end if;
            if check_continuous then
                write(l_out, string'("CONTINUOUS_PASS name=") & sc_name(1 to name_len));
                writeline(output, l_out);
            end if;

            -- Ensure no extra spurious output arrives for 20 idle cycles
            s_axis_tvalid <= '0';
            m_axis_tready <= '1';
            for tail in 1 to 20 loop
                wait until rising_edge(clk);
                assert m_axis_tvalid = '0'
                    report "Spurious extra output after scenario " & sc_name(1 to name_len)
                    severity failure;
            end loop;

            write(l_out, string'("SCENARIO_PASS name=") & sc_name(1 to name_len)
                & string'(" in=") & integer'image(n_in)
                & string'(" out=") & integer'image(n_exp)
                & string'(" cycles=") & integer'image(cyc)
                & string'(" warmup_done=") & std_logic'image(frame_warmup_done));
            writeline(output, l_out);

            if measure_timing then
                write(l_out, string'("TIMING first_in_to_first_out=") & integer'image(f0_first_out_cyc - f0_first_in_cyc)
                    & string'(" last_in_to_first_out=") & integer'image(f0_first_out_cyc - f0_last_in_cyc)
                    & string'(" frame_period_in=") & integer'image(f1_first_in_cyc - f0_first_in_cyc)
                    & string'(" frame_period_out=") & integer'image(f1_first_out_cyc - f0_first_out_cyc)
                    & string'(" frame0_out_span=") & integer'image(f0_last_out_cyc - f0_first_out_cyc + 1));
                writeline(output, l_out);
            end if;
        end loop;

        file_close(manifest_f);

        write(l_out, string'("TB_PASS scenarios=") & integer'image(n_scen)
            & string'(" total_outputs=") & integer'image(total_out_checked)
            & string'(" stall_hold_checks=") & integer'image(total_stall_holds)
            & string'(" errors=") & integer'image(total_errors));
        writeline(output, l_out);

        sim_done <= true;
        wait;
    end process p_test;

end architecture sim;
