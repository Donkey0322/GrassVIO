const completion = {
  "name": "grassvio-rgb-benchmark",
  "description": "Run the ORB, SIFT, HOG, and BFM study on simulated views.",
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
      "description": "List bags in data/."
    },
    {
      "name": "--bag",
      "description": "Score this recording only."
    },
    {
      "name": "--all",
      "description": "Score every bag in data/."
    },
    {
      "name": "--frames",
      "description": "Source frames per recording. Default: 30."
    },
    {
      "name": "--out",
      "description": "Root for source/, simulation/, and feature/."
    },
    {
      "name": "--input",
      "description": "Folder of existing extracts."
    },
    {
      "name": "--force",
      "description": "Rebuild simulations and scores."
    }
  ]
};

export default completion;
