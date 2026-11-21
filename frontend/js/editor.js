// Code Editor controller with Monaco Editor and graceful textarea fallback
class StrategyEditor {
  constructor(containerId, initialCode = "") {
    this.containerId = containerId;
    this.initialCode = initialCode;
    this.monacoInstance = null;
    this.fallbackTextarea = null;
    this.onRunCallback = null;
  }

  init(onReady) {
    const container = document.getElementById(this.containerId);
    if (!container) return;

    if (window.require && window.require.config) {
      // Configure Monaco AMD loader
      window.require.config({
        paths: { vs: "https://cdnjs.cloudflare.com/ajax/libs/monaco-editor/0.45.0/min/vs" }
      });

      window.require(["vs/editor/editor.main"], () => {
        container.innerHTML = "";
        monaco.editor.defineTheme("bf-light", {
          base: "vs",
          inherit: true,
          rules: [{ token: "comment", foreground: "8a8e98" }],
          colors: {
            "editor.background": "#ffffff",
            "editor.lineHighlightBackground": "#f4f5f7",
            "editor.lineHighlightBorder": "#00000000",
            "editorLineNumber.foreground": "#c4c7cc",
            "editorLineNumber.activeForeground": "#4d4a43",
            "editorCursor.foreground": "#2563eb",
            "editor.selectionBackground": "#2563eb26",
            "editorIndentGuide.background1": "#ece9e2",
          },
        });
        monaco.editor.defineTheme("bf-dark", {
          base: "vs-dark",
          inherit: true,
          rules: [{ token: "comment", foreground: "6a6e79" }],
          colors: {
            "editor.background": "#0d0f12",
            "editor.lineHighlightBackground": "#16191d",
            "editor.lineHighlightBorder": "#00000000",
            "editorLineNumber.foreground": "#3a3f46",
            "editorLineNumber.activeForeground": "#b0a898",
            "editorCursor.foreground": "#60a5fa",
            "editor.selectionBackground": "#60a5fa33",
            "editorIndentGuide.background1": "#23211d",
          },
        });
        this.monacoInstance = monaco.editor.create(container, {
          value: this.initialCode,
          language: "python",
          theme: document.documentElement.dataset.theme === "dark" ? "bf-dark" : "bf-light",
          fontSize: 13,
          fontFamily: "'Geist Mono', 'SF Mono', Menlo, monospace",
          padding: { top: 12 },
          lineHeight: 20,
          minimap: { enabled: false },
          automaticLayout: true,
          scrollBeyondLastLine: false,
          tabSize: 4,
          insertSpaces: true,
          lineNumbers: "on",
          lineDecorationsWidth: 10,
          renderLineHighlight: "all",
        });

        // Add Cmd+Enter / Ctrl+Enter run action
        this.monacoInstance.addCommand(
          monaco.KeyMod.CtrlCmd | monaco.KeyCode.Enter,
          () => {
            if (this.onRunCallback) this.onRunCallback();
          }
        );

        if (onReady) onReady();
      });
    } else {
      // Fallback textarea
      this._setupFallback(container);
      if (onReady) onReady();
    }
  }

  _setupFallback(container) {
    container.innerHTML = "";
    const textarea = document.createElement("textarea");
    textarea.className = "editor-fallback";
    textarea.value = this.initialCode;
    textarea.spellcheck = false;

    // Handle Tab key
    textarea.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        if (this.onRunCallback) this.onRunCallback();
        return;
      }
      if (e.key === "Tab") {
        e.preventDefault();
        const start = textarea.selectionStart;
        const end = textarea.selectionEnd;
        textarea.value = textarea.value.substring(0, start) + "    " + textarea.value.substring(end);
        textarea.selectionStart = textarea.selectionEnd = start + 4;
      }
    });

    container.appendChild(textarea);
    this.fallbackTextarea = textarea;
  }

  setTheme(dark) {
    if (window.monaco) monaco.editor.setTheme(dark ? "bf-dark" : "bf-light");
  }

  getCode() {
    if (this.monacoInstance) {
      return this.monacoInstance.getValue();
    }
    if (this.fallbackTextarea) {
      return this.fallbackTextarea.value;
    }
    return "";
  }

  setCode(code) {
    if (this.monacoInstance) {
      this.monacoInstance.setValue(code);
    } else if (this.fallbackTextarea) {
      this.fallbackTextarea.value = code;
    }
  }

  onRun(callback) {
    this.onRunCallback = callback;
  }
}

window.StrategyEditor = StrategyEditor;
