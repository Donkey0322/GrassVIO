const completion = {
  "name": "grassvio-wind-trajectory",
  "description": "Compare filtered and unfiltered VO on labeled wind and no-wind segments.",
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
      "description": "List eligible wind takes from segments.csv."
    },
    {
      "name": "--bag",
      "description": "Recording id. Repeat for several."
    },
    {
      "name": "--all",
      "description": "Run every eligible take."
    },
    {
      "name": "--out",
      "description": "Output directory."
    },
    {
      "name": "--input",
      "description": "Extracted source root, passed as --extracts."
    }
  ]
};

export default completion;
