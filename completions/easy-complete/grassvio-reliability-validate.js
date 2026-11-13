const completion = {
  "name": "grassvio-reliability-validate",
  "description": "Validate scores on synthetic wind and the reviewed real points.",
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
      "description": "List recordings named in the review table."
    },
    {
      "name": "--all",
      "description": "Run the full validation."
    },
    {
      "name": "--out",
      "description": "Output directory."
    },
    {
      "name": "--input",
      "description": "Extracted source root."
    },
    {
      "name": "--review",
      "description": "wind_point_review.csv."
    }
  ]
};

export default completion;
