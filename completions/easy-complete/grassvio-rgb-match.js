const completion = {
  "name": "grassvio-rgb-match",
  "description": "Match two RGB frames and save Lowe ratio-test coordinates.",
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
      "description": "Recording id under out/source."
    },
    {
      "name": "--input",
      "description": "Extracted recording directory."
    },
    {
      "name": "--a",
      "description": "First original RGB frame."
    },
    {
      "name": "--b",
      "description": "Second original RGB frame."
    },
    {
      "name": "--method",
      "description": "Descriptor. Default: orb."
    },
    {
      "name": "--out",
      "description": "Output directory."
    },
    {
      "name": "--sequence",
      "description": "Score every consecutive pair without drawing each one."
    }
  ]
};

export default completion;
