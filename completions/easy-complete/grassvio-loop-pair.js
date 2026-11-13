const completion = {
  "name": "grassvio-loop-pair",
  "description": "Register one labeled revisit pair directly, without accumulating the path.",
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
      "description": "List loop recordings and revisit frames from revisits.csv."
    },
    {
      "name": "--bag",
      "description": "Recording id. Repeat for several."
    },
    {
      "name": "--all",
      "description": "Register every labeled revisit."
    },
    {
      "name": "--input",
      "description": "Extracted source root."
    },
    {
      "name": "--out",
      "description": "Output directory."
    }
  ]
};

export default completion;
