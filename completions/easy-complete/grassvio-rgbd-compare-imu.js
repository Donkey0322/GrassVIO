const completion = {
  "name": "grassvio-rgbd-compare-imu",
  "description": "Compare per-pair RGB-D and continuous-IMU rotation and translation on reviewed walks.",
  "options": [
    {
      "name": [
        "-h",
        "--help"
      ],
      "description": "Show this command's help."
    },
    {
      "name": "--list",
      "description": "List reviewed moving clips with no visible wind."
    },
    {
      "name": "--bag",
      "description": "Restrict the eligible clips to this recording."
    },
    {
      "name": "--all",
      "description": "Run every eligible clip."
    },
    {
      "name": "--input",
      "description": "Extracted source root."
    },
    {
      "name": "--out",
      "description": "Output directory. Default: out/feature/motion_carried."
    }
  ]
};

export default completion;
