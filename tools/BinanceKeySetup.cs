// Build with build_binance_key_setup.ps1. No network, console, or decryption path.
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Security;
using System.Security.Cryptography;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

internal static class BinanceKeySetup
{
    private const string RelativePath = @"TradingSystem\BinanceSpot.v1.dpapi";

    // DPAPI CurrentUser payload: UTF-16LE API key, LF, secret. No BOM.
    private static void Append(SecureString result, SecureString input)
    {
        if (input.Length < 16 || input.Length > 256) throw new ArgumentException();
        IntPtr raw = Marshal.SecureStringToBSTR(input);
        try
        {
            for (int i = 0; i < input.Length; ++i)
            {
                int c = Marshal.ReadInt16(raw, i * 2);
                if (c < 33 || c > 126) throw new ArgumentException();
                result.AppendChar((char)c);
            }
        }
        finally { Marshal.ZeroFreeBSTR(raw); }
    }

    internal static void Store(string target, SecureString key, SecureString secret, bool replace)
    {
        byte[] encrypted;
        using (var pair = new SecureString())
        {
            Append(pair, key);
            pair.AppendChar('\n');
            Append(pair, secret);
            pair.MakeReadOnly();
            byte[] bytes = new byte[pair.Length * 2];
            var ptr = Marshal.SecureStringToBSTR(pair);
            try {
                Marshal.Copy(ptr, bytes, 0, bytes.Length);
                encrypted = ProtectedData.Protect(bytes, null, DataProtectionScope.CurrentUser);
            } finally {
                Marshal.ZeroFreeBSTR(ptr);
                Array.Clear(bytes, 0, bytes.Length);
            }
        }
        string directory = Path.GetDirectoryName(target);
        Directory.CreateDirectory(directory);
        if ((File.GetAttributes(directory) & FileAttributes.ReparsePoint) != 0)
            throw new IOException();
        string staging = Path.Combine(directory, Guid.NewGuid().ToString("N") + ".tmp");
        using (var file = new FileStream(staging, FileMode.CreateNew, FileAccess.Write, FileShare.None)) {
            file.Write(encrypted, 0, encrypted.Length);
            file.Flush(true);
        }
        try {
            if (replace) File.Replace(staging, target, null);
            else File.Move(staging, target);
        } finally {
            if (File.Exists(staging)) File.Delete(staging);
        }
    }

    private static readonly Brush Ink = new SolidColorBrush(Color.FromRgb(23, 42, 67));
    private static readonly Brush Teal = new SolidColorBrush(Color.FromRgb(0, 105, 98));
    private static TextBlock Label(Panel panel, string text, double size, int top, bool bold)
    {
        var label = new TextBlock {
            Text = text, FontSize = size, TextWrapping = TextWrapping.Wrap,
            Foreground = Ink, Margin = new Thickness(0, top, 0, 0),
            FontWeight = bold ? FontWeights.Bold : FontWeights.Normal
        };
        panel.Children.Add(label);
        return label;
    }

    private static PasswordBox Field(Panel panel, string name)
    {
        Label(panel, name, 14, 16, true);
        var box = new PasswordBox {
            Padding = new Thickness(9, 7, 9, 7), FontSize = 16,
            Margin = new Thickness(0, 6, 0, 0), AllowDrop = false,
            ContextMenu = null
        };
        System.Windows.Automation.AutomationProperties.SetName(box, name);
        InputMethod.SetIsInputMethodEnabled(box, false);
        panel.Children.Add(box);
        return box;
    }

    internal static Window CreateWindow()
    {
        var panel = new StackPanel { Margin = new Thickness(28, 22, 28, 24) };
        var window = new Window {
            Title = "TradingSystem  |  바이낸스 API 키 보관",
            FontFamily = new FontFamily("Malgun Gothic"), FontSize = 14,
            Width = Math.Min(540, SystemParameters.WorkArea.Width),
            SizeToContent = SizeToContent.Height, MaxHeight = SystemParameters.WorkArea.Height,
            WindowStartupLocation = WindowStartupLocation.CenterScreen,
            Background = Brushes.White,
            Content = new ScrollViewer { Content = panel, VerticalScrollBarVisibility = ScrollBarVisibility.Auto }
        };
        Label(panel, "TradingSystem    /    Binance Spot    ·    HMAC", 13, 0, true).Foreground = Teal;
        Label(panel, "바이낸스 API 키 보관", 24, 6, true);
        Label(panel, "현재 공개 호가 연구에는 키가 필요 없습니다. 계정 조회용으로 보관하려면 거래·출금 권한이 없는 읽기 전용 키를 사용하세요.", 14, 10, false);
        var key = Field(panel, "API 키  (API Key)");
        var secret = Field(panel, "시크릿 키  (Secret Key)");
        Label(panel, "현재 Windows 계정으로 암호화해 개인 폴더에 저장합니다. 같은 계정으로 실행되는 앱은 복호화할 수 있습니다.", 13, 15, false);
        Label(panel, "붙여넣기 시 클립보드 기록과 기기 간 동기화에 주의하세요.", 13, 6, false);
        Label(panel, "이 창은 키를 전송하거나 권한을 검사하지 않습니다.", 13, 6, true).Foreground = Teal;
        var status = Label(panel, "", 13, 10, true);
        status.Foreground = Brushes.Firebrick;
        var buttons = new StackPanel { Orientation = Orientation.Horizontal,
            HorizontalAlignment = HorizontalAlignment.Right, Margin = new Thickness(0, 12, 0, 0) };
        var cancel = new Button { Content = "취소", Width = 84, Height = 38, IsCancel = true };
        var save = new Button { Content = "이 PC에 저장", Width = 146, Height = 38,
            Margin = new Thickness(10, 0, 0, 0), Background = Teal, Foreground = Brushes.White,
            BorderThickness = new Thickness(0), FontWeight = FontWeights.Bold };
        buttons.Children.Add(cancel);
        buttons.Children.Add(save);
        panel.Children.Add(buttons);
        window.Loaded += delegate { key.Focus(); };
        window.Closed += delegate { key.Clear(); secret.Clear(); };
        cancel.Click += delegate { window.Close(); };
        save.Click += delegate {
            try {
                using (var a = key.SecurePassword)
                using (var b = secret.SecurePassword)
                {
                    if (a.Length == 0 || b.Length == 0) {
                        status.Text = "API 키와 시크릿 키를 모두 입력하세요.";
                        return;
                    }
                    string root = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                    if (String.IsNullOrEmpty(root) || root.IndexOf("!sandbox.", StringComparison.OrdinalIgnoreCase) >= 0) {
                        status.Text = "임시 프로필에는 저장할 수 없습니다. 파일 탐색기에서 프로그램을 직접 여세요.";
                        return;
                    }
                    string target = Path.Combine(root, RelativePath);
                    bool replace = File.Exists(target);
                    string question = replace ? "기존 키 두 개를 새 값으로 교체할까요?" : "두 키를 암호화하여 저장할까요?";
                    if (MessageBox.Show(window, question + "\n\n" + target, "저장 확인",
                        MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No)
                        != MessageBoxResult.Yes) return;
                    Store(target, a, b, replace);
                }
                key.Clear();
                secret.Clear();
                MessageBox.Show(window, "현재 Windows 계정으로 암호화해 저장했습니다.\n바이낸스에 연결하지 않았습니다.",
                    "저장 완료", MessageBoxButton.OK, MessageBoxImage.Information);
                window.Close();
            }
            catch (ArgumentException) { status.Text = "공백 없이 각각 16~256자의 영문·숫자·기호로 입력하세요."; }
            catch (Exception) { status.Text = "저장을 완료하지 못했습니다. 개인 폴더의 쓰기 권한을 확인하세요."; }
        };
        return window;
    }

    [STAThread]
    private static void Main()
    {
        new Application().Run(CreateWindow());
    }
}
