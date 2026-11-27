# KINETIX-3R
Design and Kinematic Simulation of a 3-DOF Robotic Manipulator for Automated Pick-and-Place Operations

Ayush Parmar | Mathematics and Computing | Third year, fifth semester | Dr. B. R. Ambedkar National Institute of Technology, Jalandhar | Def-Space Autumn Internship 2026

## Overview
A virtual three-revolute-joint arm (100 mm base height, 200 mm upper arm, 150 mm forearm) executes a pick-and-place task using standard DH transformations, analytical forward/inverse kinematics, signed-radius branch selection and minimum-jerk Cartesian interpolation. The payload follows the TCP through scripted attachment/release logic.

## Run
Python 3: `pip install -r requirements.txt`, then `python KINETIX_3R_corrected.py`. In Colab, upload the script and run `%run /content/KINETIX_3R_corrected.py`. The program creates `output_3dof_pick_place/` with plots, GIF, CSV, validation summary and URDF, then creates a ZIP. No GPU or ROS installation is required.

## Results
- 7/7 automated validation tests passed; 2,000/2,000 randomized IK targets reconstructed.
- 781 samples at 0.02 s intervals, 15.60 s cycle, 902.020 mm Cartesian path.
- Maximum numerical reconstruction error: 1.687e-13 mm; RMS: 6.325e-14 mm.
- Final virtual payload placement error: 6.355e-14 mm; payload destination: (100, 200, 50) mm.

## Files
- `KINETIX_3R_corrected.py`: reproducible source.
- `results/`: original corrected plots, CSV, URDF and validation summary.
- `docs/`: technical report PDF and walkthrough deck.
- `demo/`: animation (full package only; the small submission ZIP omits it).

## Limitations
Kinematics only: numerical errors are not physical accuracy. No independent gripper orientation, forces, torques, collision testing or physical grasp dynamics. URDF is manually authored and checked at XML transform/limit level, not tested in a dedicated simulator; no CAD export. AI assistance was used in development and documentation.
