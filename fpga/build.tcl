cd [file dirname [file normalize [info script]]]
set_param general.maxThreads 4
set part xc7k160tffg676-2
file mkdir reports
create_project -in_memory -part $part
foreach source {channelizer_pkg dsp_math_pkg pfb_channelizer_64} {
    read_vhdl -vhdl2008 ../rtl/${source}.vhd
}
read_xdc core.xdc
synth_design -top pfb_channelizer_64 -part $part -mode out_of_context
report_utilization -file reports/synth_utilization.rpt
write_checkpoint -force synth.dcp
opt_design
place_design
phys_opt_design
route_design
write_checkpoint -force routed.dcp
report_utilization -file reports/routed_utilization.rpt
report_timing_summary -delay_type min_max -report_unconstrained -file reports/routed_timing.rpt
report_route_status -file reports/route_status.rpt
set clock [get_clocks core_clk]
set setup [get_property SLACK [get_timing_paths -from $clock -to $clock -max_paths 1]]
set hold [get_property SLACK [get_timing_paths -from $clock -to $clock -delay_type min -max_paths 1]]
set fh [open reports/results.tsv w]
puts $fh "period_ns\tsetup_slack_ns\thold_slack_ns"
puts $fh "15.625\t$setup\t$hold"
close $fh
puts "RESULT setup=$setup hold=$hold"
if {$setup < 0 || $hold < 0} {
    error "Core timing failed at 64 MHz"
}
