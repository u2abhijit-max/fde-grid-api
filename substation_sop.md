400kV/220kV EHV Substation Protection & Fault Response SOP Manual

Document ID: EHV-SOP-400-01
Revision: 2.0 (Operational Reference — Dhule 400kV/220kV Substation)
Scope: Control-room shift engineers, protection & testing (P&T) teams, and maintenance crews handling 400kV/220kV feeders, busbars, and Inter-Connecting Transformers (ICTs).



1. General Control-Room & Safety Protocols

SOP-1.1: Pre-Inspection Safety, Permit-to-Work (PTW) & Coordination

All post-fault physical switchyard inspections and relay testing activities must comply with standard EHV electrical safety rules before personnel enter live bay premises.



Do not approach tripped equipment or perform bushing/CT/CVT visual checks from unsafe clearance distances until the associated bay isolators are physically opened and verified, or Permit-to-Work (PTW) with Lockout-Tagout (LOTO) and earthing is issued as applicable.

Immediately inform the Regional/State Load Despatch Centre (SLDC) before manual trial charging, opening bus couplers, or isolating any 400kV/220kV transmission line or ICT.

Record all relay target flags, LED indications, annunciator window messages, and exact GPS-synchronized event timestamps in the control-room tripping log prior to resetting any relay flag or annunciator.

Confirm SF6 breaker gas pressure gauges and DC supply battery voltage (110V DC / 220V DC) for the affected bay immediately after a trip event.



2. Transmission Line Protection Procedures

SOP-2.1: Distance Protection (21) — Zone-1 Trip & Auto-Reclose (79)

Distance Protection Relay (21) Zone-1 provides high-speed instantaneous clearance (typically 20–40 ms) covering approximately 80% of the protected transmission line impedance.



Single-Phase Successful Auto-Reclose (79):
If a transient single-line-to-ground fault clears via successful Auto-Reclose (79) (typical dead time 1.0 s on 400kV lines), record the phase, fault distance locator reading, fault current magnitude, and relay zone flag.
Keep the line under heightened control-room monitoring for 24 hours. Report the successful AR event to SLDC during routine logging.
Schedule corridor patrolling near the computed fault distance location (tower span +/- 2 km) during daylight hours to check for bird droppings, flashover marks, kite strings, or tree/crop clearance issues.

Unsuccessful Auto-Reclose / Three-Phase Lockout:
Do not attempt repeated manual trial charging beyond utility-approved limits (normally zero manual trial after a confirmed 3-phase fault or after an unsuccessful AR on permanent fault without SLDC approval).
Download Disturbance Recorder (DR) COMTRADE files and Event Logger (EL) records before attempting breaker re-closure.
Inspect line isolator jaws, surge arresters (LA surge counter reading), capacitive voltage transformers (CVT), and jumper connections in the switchyard.


SOP-2.2: Distance Protection (21) — Zone-2 & Zone-3 Delayed Trips

Zone-2 protection typically covers 120% of the protected line impedance with a delayed operating time (300–400 ms), serving as remote backup for the far-end busbar and adjacent line start. Zone-3 operates with longer delay (1.0–1.5 s) as wide-area remote backup.



Verify whether carrier/PLCC/OPGW permissive intertripping (PUTT/POTT/DEF) failed to accelerate tripping during a Zone-2 fault near the far-end substation.

Coordinate immediately with the remote-end 400kV/220kV substation control room to compare relay zone flags, DR waveforms, and carrier send/receive logs.

Check whether a persistent Zone-2 trip represents a bus fault or non-clearing feeder fault at the adjacent station before authorizing trial charging.

Escalate recurring Zone-2 trippings on the same feeder (for example, repeated trips on a 400kV Dhule-Bableshwar corridor within 24 hours) to the Protection & Testing (P&T) division to audit zone reach settings, CVT secondary voltages, and carrier health.


SOP-2.3: Backup Overcurrent & Earth Fault Protection (50/51, 50N/51N, 67N)

Overcurrent (50/51) and directional/non-directional Earth Fault (50N/51N, 67N) relays serve as backup protection for phase and high-resistance ground faults when primary Distance (21) does not clear the fault.



Confirm why primary Distance (21) protection did not operate first: inspect DR traces for current magnitude, fault impedance loop, CVT fuse-fail flags, and PT/VT secondary MCB status.

For high-resistance earth faults picked up by directional earth fault (67N / DEF), inspect corridor vegetation clearance, snapped conductors, and polluted/cracked insulator strings along the estimated distance span.

Verify time-grading and current-pickup coordination curves with downstream 220kV feeders to eliminate sympathetic mal-operation.

Inspect the breaker trip circuit supervision relay (TCS), trip coils, and bay DC distribution fuse/MCB health.



3. Power Transformer & ICT Protection Procedures

SOP-3.1: Transformer Differential Protection (87T) — 400kV/220kV ICT Trip

A Differential Protection (87T) trip on a 400kV/220kV Inter-Connecting Transformer (ICT) indicates an internal electrical fault within the CT differential zone (windings, internal leads, bushings, or tap changer compartment).



CRITICAL — STRICT NO-CHARGING RULE: NEVER re-energize or trial-charge an ICT that has tripped on Differential (87T) or Master Trip Relay (86) lockout until full electrical diagnostics are completed and written clearance is granted by Executive Engineer (Testing) / Superintending Engineer and SLDC.

Immediately verify whether simultaneous mechanical protections operated: Buchholz relay (trip/alarm), Oil Surge Relay (OSR) on OLTC, Pressure Relief Device (PRD), Winding Temperature Indicator (WTI), or Oil Temperature Indicator (OTI).

Visually inspect from safe distance for oil spray, smoke, displaced PRD flags, cracked HV/IV/LV condenser bushings, or LA flashover marks.

Collect oil samples from the main tank and Buchholz chamber for Dissolved Gas Analysis (DGA) to check for acetylene, hydrogen, methane, and ethylene indicating arcing or thermal breakdown.

Mandatory P&T pre-charging test suite before any energization approval:
Insulation Resistance (IR / Megger) and Polarization Index (PI) on HV, IV, LV, and tertiary windings.
Transformer Turns Ratio (TTR) and winding resistance across tap positions.
Sweep Frequency Response Analysis (SFRA) if mechanical winding deformation is suspected.
Bushing capacitance and tan-delta checks, plus differential CT polarity/ratio and relay stability test.


SOP-3.2: Mechanical Transformer Protections (63 Buchholz, PRD, OSR, WTI/OTI)

Mechanical relays detect gas accumulation, pressure surges, and thermal overloads inside oil-immersed power transformers.



Differentiate clearly between Alarm contacts (e.g., slow Buchholz gas accumulation) and Trip contacts (rapid oil surge).

Check Buchholz gas sample color and flammability using approved testing kits: white/clear combustible gas often indicates insulation decomposition; yellow/grey suggests paper or arcing fault.

Inspect cooling bank health (radiator fans and oil circulation pumps), auto/manual changeover relays, and ambient thermal loading profiles against nameplate MVA ratings.

Confirm conservator magnetic oil level gauge (MOG) readings and silica gel breather condition before returning the transformer to service.



4. Busbar & Breaker Failure Protection

SOP-4.1: Busbar Protection (87B) & Local Breaker Backup (50BF / LBB)

Busbar Differential (87B) and Breaker Failure / Local Breaker Backup (50BF / LBB) operations are high-impact station events that isolate an entire bus section and trip multiple connected bays simultaneously.



CRITICAL — FULL BUS ISOLATION ASSESSMENT: Do not re-energize the tripped bus section until every bay connected to that bus has been visually inspected and confirmed fault-free, and SLDC approves staged bus restoration.

Check both the Check Zone and Discriminating Zone flags on the 87B panel, along with isolator auxiliary contact status indicators (89A/89B) that control bus-zone replica mapping.

For a 50BF / LBB trip, identify which circuit breaker failed to interrupt fault current within the LBB timer (typically 150–250 ms). Inspect that CB's SF6 gas pressure (alarm vs lockout), operating mechanism (spring/hydraulic/pneumatic pressure), trip coils, and pole discrepancy relay flags.

Coordinate bus transfer or double-bus switching only after verifying interlock integrity and confirming healthy bus-coupler protection.



5. Logging, Diagnostics & Shift Handover Standards

SOP-5.1: Disturbance Recorder (DR), Event Logger (EL) & Mandatory Reporting

Accurate digital fault evidence is mandatory for every EHV tripping and underpins root-cause engineering reviews.



Extract and archive DR (COMTRADE) and EL CSV/text files within 30 minutes of any 400kV/220kV trip event.

Verify GPS time synchronization across numerical relays and station SCADA so cross-substation event sequencing stays aligned to millisecond accuracy.

Submit preliminary tripping intimation to SLDC within 15 minutes and complete the formal tripping analysis report within 24 hours (or per grid-code timeline).

Flag any feeder experiencing 2 or more trips or auto-recloses within a rolling 24-hour window as a Recurrent Fault Pattern requiring immediate line patrolling and relay audit.


SOP-5.2: Control-Room Shift Handover & Severity Classification Matrix

Every outgoing control-room shift engineer must classify shift severity consistently before signing over operations to the incoming engineer:



LOW: Zero trips, or a single transient line fault cleared by successful Auto-Reclose (79) with normal post-fault loading.

MODERATE: Single feeder lockout or trip on non-critical voltage level with stable system redundancy and no equipment damage indicators.

HIGH: Persistent Zone-2/Zone-3 trip, backup Overcurrent (50/51) trip suggesting primary relay review, or repeated trips on the same 400kV feeder within 24 hours.

CRITICAL: Any Transformer Differential (87T) trip, Busbar Differential (87B) trip, Breaker Failure (50BF / LBB) operation, multi-bay outage, or suspected physical equipment failure.
