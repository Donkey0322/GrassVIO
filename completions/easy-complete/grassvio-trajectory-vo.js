const completion = {
  "name": "grassvio-trajectory-vo",
  "description": "Chain adjacent RGB-D poses into one camera trajectory.",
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
      "description": "Run every extract."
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
      "description": "Feature method. Default: orb."
    },
    {
      "name": "--stride",
      "description": "Keep every Nth RGB frame."
    }
  ]
};

export default completion;
