#!/usr/bin/env python3
"""View fuzzy association rules for an example file or CSV."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext

from apriori import mine_file


def onOpen(root, output):
    filename = filedialog.askopenfilename(
        parent=root, initialdir=Path(__file__).parent,
        filetypes=[("Datasets", "*.py *.csv"), ("All files", "*")],
    )
    if not filename:
        return
    try:
        rules = mine_file(filename)
    except (OSError, ValueError) as exc:
        messagebox.showerror("Cannot open dataset", str(exc), parent=root)
        return

    root.title(f"Fuzzy Apriori — {Path(filename).name}")
    output.config(state=tk.NORMAL)
    output.delete("1.0", tk.END)
    output.insert(tk.END, "\n".join(map(str, rules)) or "No rules meet the thresholds.")
    output.config(state=tk.DISABLED)


def main():
    root = tk.Tk()
    root.title("Fuzzy Apriori")
    output = scrolledtext.ScrolledText(root, width=100, height=25, wrap=tk.WORD)
    output.insert(tk.END, "Use File > Open to select a dataset.")
    output.config(state=tk.DISABLED)
    output.pack(expand=True, fill=tk.BOTH)

    menu = tk.Menu(root)
    root.config(menu=menu)
    files = tk.Menu(menu, tearoff=False)
    menu.add_cascade(label="File", menu=files)
    files.add_command(label="Open…", command=lambda: onOpen(root, output))
    files.add_separator()
    files.add_command(label="Exit", command=root.destroy)
    help_menu = tk.Menu(menu, tearoff=False)
    menu.add_cascade(label="Help", menu=help_menu)
    help_menu.add_command(
        label="About…",
        command=lambda: messagebox.showinfo(
            "Fuzzy Apriori", "Mine fuzzy association rules from quantitative data.", parent=root
        ),
    )
    root.mainloop()


if __name__ == "__main__":
    main()
