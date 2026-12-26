# 64-Channel FPGA PFB Channelizer

A standalone VHDL-2008 polyphase filter bank (PFB) and FFT channelizer for complex 16-bit IQ. It splits the input band into 64 uniformly spaced subbands and accepts **one complex sample per clock** with a ready downstream interface. The core met **64 MHz post-route timing** on a Xilinx Kintex-7 XC7K160T.

## Architecture

```mermaid
flowchart LR
    IN["Complex IQ input<br/>16-bit I + 16-bit Q"] --> PFB["64-phase FIR<br/>8 taps per phase"]
    PFB --> CAP["Capture frame buffer<br/>Bit-reversed FFT input"]
    CAP --> FFT["64-point radix-2 DIT FFT<br/>Four parallel butterflies"]
    FFT --> OUTBUF["Output frame buffer"]
    OUTBUF --> OUT["Complex IQ output<br/>Bin index + frame end"]
```

The PFB registers its products before a balanced sum. The FFT registers operand reads and complex products before rounding and writing results. Each of its six stages issues four butterflies per cycle for eight cycles, then drains the pipeline for two cycles. A full FFT takes 60 cycles. Separate capture, FFT and output buffers let the core receive and transmit successive frames every 64 cycles.

- **DSP configuration.** A 512-tap Kaiser-windowed prototype and critical decimation by 64. At 64 MS/s, the channel spacing and per-channel sample rate are both 1 MHz.
- **Fixed point.** Signed 16-bit IQ, signed 16-bit filter coefficients and twiddles, 36-bit FIR accumulation and an 18-bit FFT datapath. The FFT scales by 1/2 at each stage. Rounding is nearest with ties to even, with signed saturation at the width boundaries.
- **Streaming interface.** IQ is packed as I in bits 15:0 and Q in bits 31:16. Output bins are in natural FFT order, with bin 0 at DC, bin 32 at negative Nyquist and bin 63 at one channel spacing below DC. The frame-end flag marks bin 63.
- **Flow control.** Input and output use ready/valid handshakes. An output stall holds the IQ and metadata stable and propagates backpressure when the buffers fill. A synchronous reset discards queued and in-flight work and masks both interfaces during reset. The first seven frames use zero-filled history. The warm-up flag rises after the eighth frame is emitted.

## Verification

The full suite passed **23 tests** with Python 3.11.9 and GHDL 6.1.0. The RTL scoreboard compared **7,744 outputs bit-for-bit** against the Python integer model across 12 scenarios and checked output stability over **4,758 stalled cycles**.

- Continuous input and output were checked cycle by cycle with zero input and a nonzero tone over 640 samples each.
- Reset was exercised during frame capture, during FFT processing and while an output bin was stalled.
- DSP tests cover the 64 channel centers, positive and negative tones, channel boundaries, quantization, saturation and multitone behavior. The floating-point PFB is also checked against a direct-form filter bank.

[RTL verification results](reports/rtl_sim_report.json) · [DSP metrics](reports/dsp_metrics.json) · [Multitone plot](reports/multitone_output.png)

![Prototype filter frequency response](reports/frequency_response.png)

## FPGA timing and utilization

Both columns use **Vivado 2021.1**, the **xc7k160tffg676-2** and a **15.625 ns** clock constraint. The baseline already accepted one sample per cycle in RTL simulation. The revised pipeline improves its post-route timing at the same throughput.

| Metric | Before pipelining | After pipelining |
|---|---:|---:|
| Post-route setup slack (WNS) | -5.267 ns | **+0.781 ns** |
| Post-route hold slack (WHS) | +0.083 ns | **+0.082 ns** |
| Slice LUTs | 23,768 | 22,230 |
| Slice registers | 21,433 | 21,796 |
| DSP48E1 | 32 | 32 |
| BRAM tiles | 0 | 0 |
| First input to first output | 114 cycles | 126 cycles |
| Input and output frame period | 64 cycles | 64 cycles |

The baseline critical path ran from the FFT stage counter to an FFT data register. After pipelining the FFT, a first implementation moved the critical path to the FIR and still missed setup by 0.776 ns. Registering the FIR products and balancing the sum closed timing at 64 MHz.

[Baseline timing](fpga/reports/baseline/baseline_timing.rpt) · [Final timing](fpga/reports/routed_timing.rpt) · [Final utilization](fpga/reports/routed_utilization.rpt) · [Final routing status](fpga/reports/route_status.rpt)

This is an out-of-context implementation of the core. Timing covers internal clocked paths. Board-level clock distribution, external I/O timing and hardware operation remain unverified.

## Reproduce

Install Python 3.11 and GHDL with VHDL-2008 support. Add `ghdl` to PATH or set the `GHDL` environment variable to its executable path. Run from the repository root:

```sh
python -m pip install -r requirements.txt
python scripts/run_all.py
```

The command regenerates coefficient tables, runs the model and RTL tests, and updates the DSP reports and plots. Check that the GHDL test reports **PASSED**. Pytest skips that test when GHDL is unavailable.

With Vivado 2021.1 and Kintex-7 device support installed, run the standalone FPGA build:

```sh
vivado -mode batch -source fpga/build.tcl
```

The build writes utilization, timing and routing reports under `fpga/reports/` and generates `fpga/routed.dcp` for inspection in Vivado.

| Directory | Contents |
|---|---|
| `rtl/` | Synthesizable VHDL core, arithmetic helpers and generated tables |
| `model/` and `config/` | Floating-point and bit-exact models, prototype and coefficient configuration |
| `tests/` and `scripts/` | Automated verification and report generation |
| `reports/` and `fpga/` | DSP results, timing constraints, build script and FPGA reports |

## License

Released under the [MIT License](LICENSE).
