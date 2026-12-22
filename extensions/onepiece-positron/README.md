# OnePiece Studio for Positron

This private VSIX scaffold renders V2 workspace declarations in a native
Positron/VS Code webview. The webview receives graph declarations only—never
pandas DataFrames, ASE objects, credentials, or source calculation contents.

```bash
npm install
npm run compile
npx @vscode/vsce package
```

Install the resulting `.vsix` in Positron and run **OnePiece: Open Workflow
Canvas**. Pan with two-finger scrolling and zoom with pinch or Command/Control
scroll. Selecting a node fetches only its schema through a local Python stdio
bridge. The same bridge exposes bounded row slices and lazy profiles; the
webview never owns a scientific DataFrame.

The extension uses the `python` executable visible to Positron, so OnePiece
must be installed in that interpreter (an editable install is sufficient).
