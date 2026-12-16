# Dependency and data notes

The four directly pinned Python distributions were checked against the metadata and license files in the installed wheels.

| Distribution | Role | Upstream license record |
|---|---|---|
| robosuite 1.5.1 | Runtime Panda and arena generation | MIT, with a notice for Apache-2.0 MuJoCo portions in its LICENSE |
| mujoco 3.3.7 | Dynamics, constraint forces and state copying | Apache-2.0, with additional third-party notices in its wheel |
| NumPy 2.3.5 | Arrays and linear algebra | BSD-3-Clause, with bundled component notices |
| SciPy 1.17.0 | Initial inverse kinematics and rotations | BSD-3-Clause, with bundled component notices |

Install the pinned direct dependencies in `requirements.txt`. Binary distributions and robot assets stay in the installed packages. The scene XML is generated in memory using the installed asset paths. Redistributing a compiled environment, robot meshes, textures or a generated scene would require a separate review of the accompanying notices.

The controller and fixture code implement the insertion experiment. The robot is simulated with a rigidly mounted pin, so this example does not test grasp acquisition. Reference data consist of first-world numerical summaries and SHA-256 digests. Running the simulation regenerates each trajectory locally. The JSON and NPZ outputs contain simulation quantities. Third-party progress messages on stderr may display local installation paths.
