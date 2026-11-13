const completion = {
  "name": "grassvio-imu-trajectory",
  "description": "Integrate the continuous IMU trajectory. Position is unavailable without a reviewed rest.",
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
      "description": "List extracted recordings and whether a reviewed rest exists."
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
    },
    {
      "name": "--start-frame",
      "description": "First original RGB frame, inclusive."
    },
    {
      "name": "--end-frame",
      "description": "Last original RGB frame, inclusive."
    }
  ]
};

export default completion;
