const completion = {
  "name": "grassvio-loop-drift",
  "description": "Read start, revisit, and last-frame error from one accumulated VO trajectory.",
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
      "description": "List eligible loop recordings."
    },
    {
      "name": "--bag",
      "description": "Recording id. Repeat for several."
    },
    {
      "name": "--all",
      "description": "Run every eligible loop."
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
