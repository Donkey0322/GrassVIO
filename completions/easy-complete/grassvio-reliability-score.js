const completion = {
  "name": "grassvio-reliability-score",
  "description": "Score tracked points and write residual, component scores, and missing-value reasons.",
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
      "description": "Score every extract."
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
      "name": "--frames",
      "description": "First N RGB frames. 0 means all."
    }
  ]
};

export default completion;
