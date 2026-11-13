const completion = {
  "name": "grassvio-plot-reliability",
  "description": "Redraw score comparisons, and an RGB overlay when pixel columns and frames exist.",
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
      "description": "scores.csv, real_points.csv, or a directory containing one."
    },
    {
      "name": "--rgb",
      "description": "RGB frame directory used only for the overlay."
    }
  ]
};

export default completion;
