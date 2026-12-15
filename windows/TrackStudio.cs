// Windows desktop entry point. Meshes the existing rc-tracker environment with
// a native, windowed app. No command interpreter or child Python process.
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;

internal static class TrackStudio {
    [DllImport("kernel32", CharSet=CharSet.Unicode, SetLastError=true)]
    private static extern IntPtr LoadLibrary(string filename);
    [DllImport("python311", CallingConvention=CallingConvention.Cdecl)]
    private static extern void Py_InitializeEx(int installSignals);
    [DllImport("python311", CallingConvention=CallingConvention.Cdecl)]
    private static extern IntPtr PyImport_ImportModule(string name);
    [DllImport("python311", CallingConvention=CallingConvention.Cdecl)]
    private static extern IntPtr PyObject_GetAttrString(IntPtr obj, string name);
    [DllImport("python311", CallingConvention=CallingConvention.Cdecl)]
    private static extern IntPtr PyObject_CallNoArgs(IntPtr callable);
    [DllImport("python311", CallingConvention=CallingConvention.Cdecl)]
    private static extern void PyErr_Print();
    [DllImport("python311", CallingConvention=CallingConvention.Cdecl)]
    private static extern int Py_FinalizeEx();

    [STAThread] private static void Main() {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string env = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                                  @"anaconda3\envs\rc-tracker");
        try {
            Directory.SetCurrentDirectory(root);
            string bin = Path.Combine(env, @"Library\bin");
            Environment.SetEnvironmentVariable("PYTHONHOME", env);
            Environment.SetEnvironmentVariable("PYTHONPATH", root + ";" + Path.Combine(env,"DLLs"));
            Environment.SetEnvironmentVariable("PYTHONNOUSERSITE", "1");
            Environment.SetEnvironmentVariable("PYTHONDONTWRITEBYTECODE", "1");
            Environment.SetEnvironmentVariable("PATH", env + ";" + bin + ";" + Environment.GetEnvironmentVariable("PATH"));
            if (LoadLibrary(Path.Combine(env, "python311.dll")) == IntPtr.Zero)
                throw new Exception("Cannot load Python 3.11 from " + env);
            Py_InitializeEx(0);
            IntPtr module = PyImport_ImportModule("studio_window");
            IntPtr entry = module == IntPtr.Zero ? IntPtr.Zero : PyObject_GetAttrString(module, "main");
            if (entry == IntPtr.Zero || PyObject_CallNoArgs(entry) == IntPtr.Zero) {
                PyErr_Print();
                throw new Exception("Check the rc-tracker environment and local_data/host.log.");
            }
            Py_FinalizeEx();
        } catch (Exception ex) {
            MessageBox.Show(ex.Message, "RC Track Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
