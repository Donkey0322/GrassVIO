# Easy Complete specs

These files are generated from `src/grassvio/registry.py`:

```bash
grassvio-help --completions
```

Easy Complete 2.6 reads completion specs from the application bundle only:

`Easy Complete.app/Contents/Resources/specs/<command>.js`

A spec in this folder is not loaded. The object in each file matches the bundled
`ec.js` spec: `const completion = { name, description, options }` and
`export default completion`.

Command names at the start of a line come from the login shell `PATH`. Activating
`.venv` in a Cursor terminal does not add `.venv/bin` to that login `PATH`.
To complete `grassvio-` names, put the project virtualenv's `bin` directory on
the login `PATH`, then open a new terminal after Easy Complete is running.

Copying a generated file into the application bundle is overwritten by an app
update and is not the supported install path.
