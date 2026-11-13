const completion = {
  "name": "grassvio-imu-pair",
  "description": "Write per-pair Basic IMU motion for the reliability residual. Velocity resets each pair.",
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
      "description": "List extracted recordings."
    },
    {
      "name": "--bag",
      "description": "Recording id. Repeat for several."
    },
    {
      "name": "--all",
      "description": "Integrate every extract."
    },
    {
      "name": "--input",
      "description": "One extracted recording directory."
    },
    {
      "name": "--out",
      "description": "Output directory."
    }
  ]
};

export default completion;
