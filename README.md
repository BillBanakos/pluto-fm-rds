# Pluto+ FM stereo and RDS receiver

An FM broadcast receiver written from raw IQ in Python. It recovers stereo audio
and decodes the station name, radio text, programme type and clock time from
RDS. It does not use GNU Radio, and it only receives.

![The receiver on 91.0 MHz](docs/measured.jpg)

*Live reception of 91.0 MHz in Greece: Pluto+ with a telescopic whip on RX1. The
RDS clock (23 Dec 2026 21:58) matches the laptop clock.*

## Quick start

    pip install -e .[pluto,gui,audio,dev]

    python -m fmrds          # open the radio, antenna on RX1
    python -m fmrds gui --sim    # try it without hardware

The first start scans the band and fills the station list. Click a station, use
Previous and Next, or type a frequency. The program remembers the stations and the
last one you listened to. Tick Mono if a weak station is noisy.

Terminal commands:

    fmrds scan               # table of stations
    fmrds listen 99.2 --wav station.wav

The Python bindings are pinned to pylibiio 0.25, so install libiio 0.25 from the
[libiio releases](https://github.com/analogdevicesinc/libiio/releases).

The firmware must be set to
AD9361 or AD9364 mode, because the stock AD9363 setting does not tune below
325 MHz. The program finds
the Pluto and sets the gain by itself. It uses RX1; choose another port with
`--port 2`.

For the antenna, use a telescopic whip on RX1. A quarter wave at 98 MHz is about
75 cm, so extend it fully.

## Signal chain

    IQ 2.304 MSPS
      -> shift 300 kHz (keeps the DC spur out of the channel)
      -> channel filter, decimate by 8
      -> phase-difference discriminator -> multiplex at 288 kSPS
           |-> 19 kHz pilot filter -> phase a
           |-> L+R low-pass ----------------------> audio 48 kSPS
           |-> times sin(2a) -> L-R low-pass -----> audio 48 kSPS
           '-> times exp(-j3a) -> RDS at 24 kSPS
                 -> matched filter -> bit timing -> BPSK axis
                 -> differential decoder -> block sync -> groups

- **Carriers.** The pilot is filtered to an analytic signal. Its square gives the
  38 kHz stereo carrier and its cube gives the 57 kHz RDS carrier, so neither
  needs its own loop.
- **Bit timing.** The matched filter output energy has a spectral line at
  1187.5 Hz. The phase of that line sets the sampling instant.
- **Block sync.** The decoder locks after three valid 26-bit blocks with the right
  spacing and order.
- **Error correction.** One wrong symbol flips two neighbouring bits. For a failed
  block, the decoder flips one or two of the six least reliable symbols and
  repeats the check. Repaired data counts only when it arrives twice.

## Simulated performance

The simulator builds a full station: stereo multiplex, pilot, encoded RDS, FM
modulation and noise. RDS deviation is 3 kHz. The carrier-to-noise ratio (CNR)
is measured in 200 kHz.

| CNR | Station name | Block errors |
|---|---|---|
| 13 dB | after 1.6 s | 1 % |
| 12 dB | after 2.0 s | 3 % |
| 11 dB | after 4.2 s | 9 % |
| 10 dB | after 4.9 s | 26 % |
| 9 dB | after 4.9 s | 57 % |

Each row is one 20 s run, with block errors counted over the last 80 blocks.
Stereo separation is above 65 dB from 400 Hz to 10 kHz. This is the limit of the
arithmetic with ideal signals. Real stations and multipath will be worse.

## Measured performance

Indoor reception in Greece on 23 December 2026, with a telescopic whip on RX1
beside the laptop.

| Station | Level | Stereo pilot | RDS |
|---|---|---|---|
| 93.0 MHz | 18 dB | yes | not decoded |
| 91.0 MHz | 17 dB | yes | PI 1201, News, clock, scrolling name `ERTnews` / `Radio` / `91.0 FM` |
| 104.8 MHz | 11 dB | yes | not decoded |
| 89.7 MHz | 9 dB | yes | not decoded |

Level is the power in 90 kHz above the quietest channel in the band. On 91.0 MHz
the pilot deviation was 9.2 to 9.6 % of 75 kHz. The RDS block error rate changed
between about 10-20 % and 60 % within a minute.

![Simulated station](docs/simulated.png)

*The same window on a simulated station at 30 dB CNR.*

## Record and replay

    fmrds capture 99.2 --seconds 10 --out station.npz
    fmrds gui --file station.npz

A capture takes about 9 MB per second.

## Limits

- RDS decoding needs the 19 kHz pilot, so RDS on mono stations is not decoded.
- Only group types 0 (name), 2 (radio text) and 4A (clock) are decoded.
- De-emphasis is 50 us, the European value.
- `scan` lists a station when it has a stereo pilot or is at least 15 dB above the
  quietest channel.

## Tests

    pytest

The tests cover the check words, false locks on random bits, clock decoding, the
full IQ-to-text chain with receiver clock errors of +-50 ppm, stereo separation,
station search, capture and replay, and
the scan with a stand-in for the Pluto, and the radio window.
