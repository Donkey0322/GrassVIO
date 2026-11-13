const completion = {
  "name": "grassvio-plot-matches",
  "description": "Draw saved matches, and inliers when the table has them, on the RGB frames.",
  "options": [
    {
      "name": [
        "-h",
        "--help"
      ],
      "description": "Show this command's help."
    },
    {
      "name": "--input",
      "description": "matches.csv written by grassvio-rgb-match or grassvio-rgbd-pose."
    }
  ]
};

export default completion;
