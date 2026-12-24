export function saveFile(file: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(file);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

export function saveCsv(name: string, csv: string) {
  saveFile(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }), name + ".csv");
}
