const completion = {
  "name": "grassvio-rgbd-pose",
  "description": "Pair depth by timestamp, align it to RGB, and estimate each frame pair with PnP.",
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
      "description": "Pose every extract under the source root."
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
      "name": "--method",
      "description": "Descriptor, or all. Default: sift."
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
