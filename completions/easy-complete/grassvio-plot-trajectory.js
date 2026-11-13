const completion = {
  "name": "grassvio-plot-trajectory",
  "description": "Redraw a loop or wind trajectory from saved tables and the label CSVs.",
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
      "description": "A trajectory directory, or a parent of several."
    },
    {
      "name": "--labels",
      "description": "revisits.csv or segments.csv. The default follows the table."
    }
  ]
};

export default completion;
