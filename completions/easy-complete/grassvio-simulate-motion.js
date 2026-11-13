const completion = {
  "name": "grassvio-simulate-motion",
  "description": "Render a planar camera motion with known geometry and IMU.",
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
      "description": "List extracted recordings that can be the texture source."
    },
    {
      "name": "--bag",
      "description": "Recording id used as the texture."
    },
    {
      "name": "--input",
      "description": "Extracted recording directory."
    },
    {
      "name": "--out",
      "description": "Output directory."
    },
    {
      "name": "--frame",
      "description": "Source RGB frame."
    }
  ]
};

export default completion;
