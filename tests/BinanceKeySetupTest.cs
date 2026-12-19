using System;
using System.IO;
using System.Security;
using System.Security.Cryptography;
using System.Text;
using System.Windows.Controls;

internal static class SetupTest
{
    [STAThread]
    private static int Main()
    {
        var window = BinanceKeySetup.CreateWindow();
        var panel = (StackPanel)((ScrollViewer)window.Content).Content;
        int count = 0;
        foreach (var control in panel.Children) {
            if (control is TextBox) return 1;
            var field = control as PasswordBox;
            if (field != null) {
                if (field.AllowDrop || field.PasswordChar == '\0') return 2;
                ++count;
            }
        }
        if (count != 2) return 3;
        window.ShowInTaskbar = false;
        window.Opacity = 0;
        window.Show();
        window.UpdateLayout();
        Console.WriteLine("Masked fields: 2. Layout: {0} x {1}", window.ActualWidth, window.ActualHeight);
        window.Close();
        string target = Path.Combine(Path.GetTempPath(), "ts-test-" + Guid.NewGuid().ToString("N") + ".dpapi");
        try {
        using (var dummy = new SecureString()) {
            foreach (char c in "dummy-local-only-1234") dummy.AppendChar(c);
            foreach (string text in new [] { "", "short", "invalid whitespace test", "newline\nrejected012", new string('x',257) }) {
                using (var invalid = new SecureString()) {
                    foreach (char c in text) invalid.AppendChar(c);
                    try {
                        BinanceKeySetup.Store(target, dummy, invalid, false);
                        return 4;
                    } catch (ArgumentException) { }
                }
            }
            Console.WriteLine("Invalid input tests: passed.");
            BinanceKeySetup.Store(target, dummy, dummy, false);
            dummy.AppendChar('2');
            try { BinanceKeySetup.Store(target, dummy, dummy, false); return 5; }
            catch (IOException) { }
            if (!Check(target, "dummy-local-only-1234")) return 6;
            BinanceKeySetup.Store(target, dummy, dummy, true);
            if (!Check(target, "dummy-local-only-12342")) return 7;
            Console.WriteLine("DPAPI round-trip, no overwrite and explicit replacement passed.");
        }
        } finally { if (File.Exists(target)) File.Delete(target); }
        return 0;
    }
    private static bool Check(string path, string value)
    {
        var cipher = File.ReadAllBytes(path);
        if (Encoding.Unicode.GetString(cipher).Contains(value)) return false;
        var decoded = ProtectedData.Unprotect(cipher, null, DataProtectionScope.CurrentUser);
        return Encoding.Unicode.GetString(decoded) == value + "\n" + value;
    }
}
