-- =============================================================================
-- Synthesizable Fixed-Point Arithmetic Helpers (VHDL-2008, numeric_std only)
-- Exact match with model/fixed_model.py:
--   - round_shift_right_even : convergent rounding (round-half-to-even)
--   - sat_signed             : two's-complement saturation clip
--   - bit_reverse            : compile-time/logic bit reversal for DIT FFT
-- =============================================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

package dsp_math_pkg is

    function round_shift_right_even(val : signed; shift : positive) return signed;
    function sat_signed(val : signed; out_width : positive) return signed;
    function bit_reverse(index : natural; num_bits : positive) return natural;

end package dsp_math_pkg;

package body dsp_math_pkg is

    function round_shift_right_even(val : signed; shift : positive) return signed is
        variable v_ext : signed(val'length downto 0);
        variable q     : signed(val'length downto 0);
        variable r     : unsigned(shift - 1 downto 0);
        variable half  : unsigned(shift - 1 downto 0);
    begin
        v_ext := resize(val, val'length + 1);
        q     := shift_right(v_ext, shift);
        r     := unsigned(v_ext(shift - 1 downto 0));
        half  := to_unsigned(0, shift);
        half(shift - 1) := '1';
        if (r > half) or ((r = half) and (q(0) = '1')) then
            return q + 1;
        else
            return q;
        end if;
    end function;

    function sat_signed(val : signed; out_width : positive) return signed is
        variable hi_val : signed(val'length - 1 downto 0);
        variable lo_val : signed(val'length - 1 downto 0);
        variable res    : signed(out_width - 1 downto 0);
    begin
        if val'length <= out_width then
            return resize(val, out_width);
        end if;

        hi_val := (others => '0');
        hi_val(out_width - 2 downto 0) := (others => '1');

        lo_val := (others => '1');
        lo_val(out_width - 2 downto 0) := (others => '0');

        if val > hi_val then
            res := (others => '1');
            res(out_width - 1) := '0';
            return res;
        elsif val < lo_val then
            res := (others => '0');
            res(out_width - 1) := '1';
            return res;
        else
            return val(out_width - 1 downto 0);
        end if;
    end function;

    function bit_reverse(index : natural; num_bits : positive) return natural is
        variable x   : unsigned(num_bits - 1 downto 0);
        variable rev : unsigned(num_bits - 1 downto 0);
    begin
        x   := to_unsigned(index, num_bits);
        rev := (others => '0');
        for i in 0 to num_bits - 1 loop
            rev(num_bits - 1 - i) := x(i);
        end loop;
        return to_integer(rev);
    end function;

end package body dsp_math_pkg;
