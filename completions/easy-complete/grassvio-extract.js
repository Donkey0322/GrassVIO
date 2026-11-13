const completion = {
  "name": "grassvio-extract",
  "description": "Extract RGB, depth, IMU, calibration, and timestamps from a bag into out/source.",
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
      "description": "List recordings in data/."
    },
    {
      "name": "--bag",
      "description": "Extract this recording id. Repeat for several."
    },
    {
      "name": "--all",
      "description": "Extract every bag in data/."
    },
    {
      "name": "--out",
      "description": "Output root. Default: out/source."
    },
    {
      "name": "--input",
      "description": "One .db3 file, or a directory of bags."
    },
    {
      "name": "--preview",
      "description": "Also write an inspection video inside the extract."
    }
  ]
};

export default completion;
