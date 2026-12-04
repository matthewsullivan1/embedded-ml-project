# Lav mic enclosure

Parametric 3D enclosure for the Seeed Studio XIAO ESP32S3 Sense (with the detachable camera removed), sized as a `40.0 x 40.0 x 16.0 mm` rounded squircle with smiling front microphone perforations, a separate cream accent ring, USB Type-C access, a bay for an optional 10 mm coin vibration motor, and a rear mount for a flat metal alligator clip.

## CAD and print files

- [build_enclosure.py](build_enclosure.py) builds all four enclosure parts and two hardware reference bodies in `build123d`, exports every `.step` and `.stl` file, and checks for zero solid interference and watertight meshes.
- `cad/lav_mic_assembly.step` is the assembled four-part solid CAD file for Autodesk Fusion, Inventor, SolidWorks, Onshape, or FreeCAD.
- `cad/lav_mic_assembly_with_hardware_ref.step` adds simplified solid stand-ins for the XIAO ESP32S3 Sense (without camera) and a `10 x 3 mm` coin motor for clearance inspection.
- `cad/front_shell.step`, `cad/back_shell.step`, `cad/accent_ring.step`, and `cad/clip_bridge.step` hold each individual part in assembled coordinates.
- `stl/front_shell.stl`, `stl/back_shell.stl`, `stl/accent_ring.stl`, and `stl/clip_bridge.stl` are watertight meshes oriented flat on `Z = 0` for support-free FDM printing.

## Hardware fitment

- Microcontroller: Seeed Studio XIAO ESP32S3 Sense (`17.8 x 21.0 mm` footprint, `9.5 mm` stacked height with the camera unplugged), seated in an `18.3 x 21.5 mm` pocket on `0.6 mm` support rails.
- Power and data: bottom USB Type-C slot (`10.4 x 4.6 mm`) with an outer overmold recess (`13.2 x 7.2 mm`, `1.4 mm` deep).
- Optional haptic actuator: `10.4 mm` diameter pocket (`3.2 mm` retaining wall height) with a `2.8 mm` wire channel routed toward the XIAO board.
- Rear clip interface: `7.4 x 1.4 mm` combined vertical slot formed between the recessed back shell and `clip_bridge`, sized for standard `6.5-7.0 mm` wide flat-backed metal alligator clips.

## Bill of materials

- Two `M2 x 10 mm` pan-head or socket-head screws (or `M2 x 12 mm` for deeper thread engagement), seated flush in the rear counterbores and self-tapping into the front `1.75 mm` pilot holes.
- One standard `6.5-7.0 mm` wide flat-backed metal alligator badge or lavalier clip.
- One optional `10 x 3 mm` coin ERM vibration motor (if haptics are populated).
- Cyanoacrylate or two-part epoxy if bonding the accent ring or rear clip bridge permanently.

## Printing and assembly notes

All four STL parts print flat with no support material at `0.16-0.20 mm` layer height (`0.4 mm` nozzle, 3 walls, 20-25% infill) in matte PLA or PETG. Print `accent_ring.stl` separately in a contrasting cream filament and press-fit it into the front groove, and print `clip_bridge.stl` in dark gray or matching filament.

To assemble, slide the flat spine of the metal alligator clip into the back channel, press the four pegs of `clip_bridge` into the rear sockets (adding a drop of adhesive through the center port if desired), seat the XIAO ESP32S3 Sense onto the cradle rails with its USB-C port facing the bottom cutout, place the coin motor into the upper circular bay if used, close the front shell over the perimeter lip, and tighten the two rear M2 screws.

## Modifying dimensions

Top-level constants in [build_enclosure.py](build_enclosure.py) control clearances, wall thickness, pocket dimensions, and cutout sizes. Re-running the script regenerates all `.step` and `.stl` files and re-runs the interference and watertightness checks.
