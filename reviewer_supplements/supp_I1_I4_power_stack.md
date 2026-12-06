# Supplement I1 / I4: measured power, energy per operation, stack peak and RAM

## What was measured

The paper's firmware was rebuilt with one extra serial command (0x0C, BENCH). Nothing else changed: the inference and calibration code are the same as in the paper. The command runs three phases of equal length back to back:

1. **Idle.** The MCU busy-waits at 72 MHz, as it does between commands in normal use. There is no sleep mode.
2. **Continuous inference.** One window from flash is preprocessed and classified, over and over (tc_preprocess + tc_infer).
3. **Repeated on-device calibration (M3L1).** Each cycle resets the parameters, accumulates first-layer statistics over 32 windows, and applies the healthy-anchored update to layer 1.

The MCU times every operation with the DWT cycle counter.

**Stack peak.** At the start, all RAM between the end of .bss and the current stack pointer is filled with a known pattern. At the end, the firmware finds the lowest word that was overwritten and reports the distance from the top of RAM (_estack). This is the peak depth over all three phases, including the call frames of main and the command handler.

**Power.** The Blue Pill was powered only from USB 5 V through a UM25 USB meter. The ST-Link was disconnected, both its USB and its SWD wires. The USB-TTL adapter was connected by GND, TX and RX only. The ADXL345 module stayed attached. So the figures are for the **whole board**: regulator, power LED, MCU and sensor module. Currents were read by eye from the UM25 display, which has 0.1 mA resolution, between seconds 10 and 25 of each phase. The test was run twice.

## Results

| Quantity | Value |
|---|---|
| Core clock | 72 MHz |
| Time per inference (preprocessing + inference) | 107.1 ms (281 inferences in 30 s) |
| Time per M3L1 calibration (32 windows + layer-1 update) | 1.20 s (26 calibrations in 30 s) |
| Calibration status | 0 (no error) in every cycle |
| **Stack peak** | **376 bytes** |
| Static RAM (.data + .bss) | 13,540 bytes |
| Static RAM + stack peak | 13,916 bytes of 20,480 bytes (68 %) |

The 107.1 ms agrees with the 106 ms inference time given in the paper. The 60 s run gave matching operation counts: 561 inferences and 51 calibrations in 60 s, implying about 107 ms and 1.18 s per operation.

| | Run 1 (30 s phases) | Run 2 (60 s phases) | Mean |
|---|---|---|---|
| Supply voltage (V) | 5.008 | 5.010 | 5.009 |
| Idle current (mA) | 19.5 | 19.3 | 19.4 |
| Inference current (mA) | 23.2 | 23.4 | 23.3 |
| Calibration current (mA) | 19.6 | 20.6 | 20.1 |
| Board power, idle (mW) | 97.7 | 96.7 | 97.2 |
| Board power, inference (mW) | 116.2 | 117.2 | 116.7 |
| Board power, calibration (mW) | 98.2 | 103.2 | 100.7 |
| Energy per inference, whole board (mJ) | 12.4 | 12.6 | 12.5 |
| Energy per inference above idle (mJ) | 2.0 | 2.2 | 2.1 |
| Energy per calibration, whole board (mJ) | 118 | 124 | 121 |
| Energy per calibration above idle (mJ) | 0.6 | 7.8 | 4.2 |

Energy per operation = voltage × phase current × time per operation. "Above idle" uses the phase current minus the idle current.

## How to read this

- **One full on-device recalibration costs about 0.12 J of whole-board energy** and takes 1.2 s. That is about the same as ten inferences (10 × 12.5 mJ). The extra current during calibration is only 0.1–1.3 mA above idle. That is close to the meter's reading resolution, so the energy above idle (0.6–7.8 mJ) is given only as a range.
- **Memory.** The calibration adds no buffer that grows with the number of windows: statistics are accumulated in place. The measured stack peak (376 B) plus all static data uses 68 % of the 20 KB SRAM.
- **Limitations.**
  - The meter measures the whole board at the USB input, including the LDO regulator and the power LED, not the MCU core alone.
  - The idle phase is a busy-wait at full clock, not a low-power sleep. So "above idle" is the cost added by the computation, not the saving a duty-cycled design could reach.
  - Currents were read from the display by eye in two runs, not logged.

## Note on a discarded number

In the 60 s run the firmware also reported 0.79 ms per inference and 30.1 ms per calibration. These values are wrong. The 32-bit sum of cycle counts wraps after 2^32 / 72 MHz ≈ 59.7 s, so it overflowed during a 60 s phase. The operation counts of that run (561 and 51) are unaffected and agree with the 30 s timings. All timings above therefore come from the 30 s run. The host script now refuses phases longer than 50 s.

Files: supp_i1_i4_bench_corrected.json (values above). Firmware change: app.c, command 0x0C (do_bench). Host script: bench_power.py.
