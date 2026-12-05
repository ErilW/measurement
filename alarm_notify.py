#!/usr/bin/env python3
"""Notifikasi alarm Windows (toast) saat script skripsi selesai.

Dipakai dengan flag --alarm di script-script skripsi (sweep_capture.py,
measure_eda.py, analyze_eda.py, run_edsr_subset.py, ukur_satu_with_model.py,
ukur_satu_foto.py). Tujuannya: script jalan lama (sweep ribuan foto, ukur SR
113 foto) bisa ditinggal, dan Eril dikasih tahu begitu selesai.

Cara kerja di Windows:
  - Kirim Windows toast notification lewat PowerShell + WinRT API bawaan
    (Windows.UI.Notifications). TIDAK BUTUH dependency pip baru.
  - Toast berisi judul + pesan, bunyi alarm yang BERULANG (loop) sampai
    toast ditutup, dan tombol "Matikan Alarm".
  - Toast memakai scenario="alarm" + duration="long": toast alarm TETAP
    di layar sampai pengguna menutupnya (tidak turun sendiri setelah
    beberapa detik seperti toast biasa), dan bunyi looping ikut berbunyi
    selama toast masih di layar. Ini perilaku alarm yang benar menurut
    dokumentasi toast Windows.
  - Bunyi alarm terikat ke toast: menekan tombol "Matikan Alarm" atau
    tombol X di toast menghentikan bunyi (toast di-dismiss).
  - Nada alarm default: Looping.Alarm2 (lebih tajam dari Looping.Alarm).
    Nada bisa dipilih lewat opsi CLI --alarm-tone (lihat bawah) atau
    parameter tone= pada send_alarm().
  - Dijalankan lewat PowerShell tersembunyi (tanpa jendela console baru).
  - SEBELUM mengirim toast, AppID didaftarkan dulu (self-registration):
    Windows 11 MEMBUANG toast WinRT tanpa error kalau AppID-nya tidak
    terdaftar. Registrasi = membuat shortcut Start Menu
    %APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\Skripsi.lnk
    yang menunjuk ke python.exe yang sedang dipakai, dengan
    AppUserModelID "Skripsi" (PKEY_AppUserModel_ID). Registrasi ini
    idempotent (dicek dulu, tidak dibuat ulang tiap kali) dan tidak
    pernah membuat send_alarm crash kalau gagal.

Di luar Windows (mis. Linux di VM): hanya print judul + pesan ke console,
return False, tidak pernah crash. Registrasi AppID di Linux adalah no-op.

Fungsi ini TIDAK PERNAH melempar exception ke pemanggil: semua kegagalan
ditangkap di dalam, fallback ke bunyi beep (winsound) + print, lalu
return False.

Batasan jujur (jangan dijanjikan lebih dari ini):
  - VOLUME bunyi toast mengikuti volume sistem Windows dan TIDAK BISA
    diatur dari kode (toast tidak punya pengaturan volume). Kalau bunyi
    masih terasa kecil, naikkan volume Windows dan cek Volume Mixer
    bagian System Sounds. Nada Alarm2 dipilih karena lebih tajam dari
    Alarm; kalau masih kurang menusuk, coba --alarm-tone Call atau
    varian Alarm3..Alarm10 / Call2..Call10.
  - Kalau laptop dalam sleep S3 penuh, tidak ada kode yang jalan, jadi
    alarm baru bunyi setelah laptop bangun dan script selesai. Kalau
    layar mati/terkunci tapi laptop tetap nyala, toast + bunyi tetap jalan.
  - Tombol "Matikan Alarm" mungkin tidak menjalankan aplikasi apa pun
    karena tidak ada aplikasi terdaftar untuk AppID toast ini, tapi
    menutup (dismiss) toast tetap menghentikan bunyi looping.
  - Kalau notifikasi Windows mati secara global atau Do Not Disturb
    menyala (Settings > System > Notifications), toast tetap dibuang
    diam-diam oleh Windows walau AppID sudah terdaftar.

Test cepat di laptop Eril (Windows):
  python alarm_notify.py --register
    (cek registrasi AppID; harus "ok" atau "skip")
  python alarm_notify.py "Tes alarm" "Kalau toast ini muncul + bunyi, alarm jalan."
  python alarm_notify.py --alarm-tone Call "Tes alarm" "Coba nada Call."
    (pilih nada: Alarm, Alarm2..Alarm10, Call, Call2..Call10)
"""

import os
import subprocess
import sys
import xml.sax.saxutils as _saxutils

APP_ID = "Skripsi"
SHORTCUT_NAME = "Skripsi.lnk"
# Nada alarm default (lebih tajam/menusuk dari Looping.Alarm). Pilihan
# lengkap: Alarm, Alarm2..Alarm10, Call, Call2..Call10 (lihat _TONE_CHOICES).
DEFAULT_TONE = "Alarm2"
ALARM_SOUND = "ms-winsoundevent:Notification.Looping." + DEFAULT_TONE
_TONE_CHOICES = (["Alarm"] + ["Alarm%d" % i for i in range(2, 11)]
                 + ["Call"] + ["Call%d" % i for i in range(2, 11)])
DISMISS_LABEL = "Matikan Alarm"
_MARKER_FILE = "skripsi_alarm_appid.txt"

# PowerShell yang menampilkan toast WinRT. {title} dan {message} sudah
# di-escape XML oleh pemanggil. Heredoc @"..."@ dipakai supaya kutip di
# dalam XML tidak bentrok dengan string PowerShell.
_PS_TOAST = r'''
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom, ContentType = WindowsRuntime] | Out-Null
$xmlText = @"
<toast scenario="alarm" duration="long">
  <visual>
    <binding template="ToastGeneric">
      <text>{title}</text>
      <text>{message}</text>
    </binding>
  </visual>
  <audio src="{sound}" loop="true" />
  <actions>
    <action content="{dismiss_label}" activationType="foreground" arguments="dismiss" />
  </actions>
</toast>
"@
$doc = New-Object Windows.Data.Xml.Dom.XmlDocument
$doc.LoadXml($xmlText)
$toast = [Windows.UI.Notifications.ToastNotification]::new($doc)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("{app_id}").Show($toast)
'''

# PowerShell yang mendaftarkan AppID toast lewat shortcut Start Menu.
# Alasan: Windows 11 membuang toast WinRT TANPA ERROR kalau AppID tidak
# terdaftar (tidak ada shortcut Start Menu dengan AppUserModelID itu).
# Script ini membuat %APPDATA%\Microsoft\Windows\Start Menu\Programs\
# Skripsi.lnk -> python.exe yang sedang dipakai, lalu menyetel
# PKEY_AppUserModel_ID ({9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}, pid 5)
# ke "Skripsi" lewat IPropertyStore. Target + AppID dibaca dari env
# ALARM_TARGET / ALARM_APPID supaya path tidak kena masalah escaping.
# Output: "OK" (dibuat/diperbarui) atau "SKIP" (sudah benar).
# Catatan C#: GetPath didefinisikan dengan pfd bertipe IntPtr dan
# dipanggil dengan IntPtr.Zero, supaya Win32 tidak menulis struktur
# WIN32_FIND_DATA ke buffer yang terlalu kecil.
_PS_REGISTER = r'''
$ErrorActionPreference = "Stop"
$csharp = @'
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class ShortcutAppId
{
    [ComImport]
    [Guid("00021401-0000-0000-C000-000000000046")]
    private class ShellLink { }

    [ComImport]
    [Guid("000214F9-0000-0000-C000-000000000046")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IShellLinkW
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszFile, int cchMaxPath, IntPtr pfd, uint fFlags);
        void GetIDList(out IntPtr ppidl);
        void SetIDList(IntPtr pidl);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszName, int cchMaxName);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string pszName);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszDir, int cchMaxPath);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string pszDir);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszArgs, int cchMaxPath);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string pszArgs);
        void GetHotkey(out short pwHotkey);
        void SetHotkey(short wHotkey);
        void GetShowCmd(out int piShowCmd);
        void SetShowCmd(int iShowCmd);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszIconPath, int cchIconPath, out int piIcon);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string pszIconPath, int iIcon);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string pszPathRel, uint dwReserved);
        void Resolve(IntPtr hwnd, uint fFlags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string pszFile);
    }

    [ComImport]
    [Guid("0000010b-0000-0000-C000-000000000046")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPersistFile
    {
        void GetClassID(out Guid pClassID);
        void IsDirty();
        void Load([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, uint dwMode);
        void Save([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, bool fRemember);
        void SaveCompleted([MarshalAs(UnmanagedType.LPWStr)] string pszFileName);
        void GetCurFile([MarshalAs(UnmanagedType.LPWStr)] out string ppszFileName);
    }

    [ComImport]
    [Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPropertyStore
    {
        void GetCount(out uint cProps);
        void GetAt(uint iProp, out PropertyKey pkey);
        void GetValue(ref PropertyKey key, out PropVariant pv);
        void SetValue(ref PropertyKey key, ref PropVariant propvar);
        void Commit();
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct PropertyKey
    {
        public Guid fmtid;
        public uint pid;
        public PropertyKey(Guid fmtid, uint pid) { this.fmtid = fmtid; this.pid = pid; }
    }

    [StructLayout(LayoutKind.Explicit, Size = 16)]
    private struct PropVariant
    {
        [FieldOffset(0)] public ushort vt;
        [FieldOffset(8)] public IntPtr ptr;
    }

    private const ushort VT_LPWSTR = 31;
    private static readonly Guid PKEY_AppUserModel_ID = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3");

    public static string GetAppId(string lnkPath)
    {
        try
        {
            var link = (IShellLinkW)new ShellLink();
            ((IPersistFile)link).Load(lnkPath, 0);
            var store = (IPropertyStore)link;
            var key = new PropertyKey(PKEY_AppUserModel_ID, 5);
            PropVariant pv;
            store.GetValue(ref key, out pv);
            if (pv.vt == VT_LPWSTR && pv.ptr != IntPtr.Zero)
                return Marshal.PtrToStringUni(pv.ptr);
            return null;
        }
        catch { return null; }
    }

    public static string GetTarget(string lnkPath)
    {
        try
        {
            var link = (IShellLinkW)new ShellLink();
            ((IPersistFile)link).Load(lnkPath, 0);
            var sb = new StringBuilder(260);
            link.GetPath(sb, sb.Capacity, IntPtr.Zero, 0);
            return sb.ToString();
        }
        catch { return null; }
    }

    public static void SetAppId(string lnkPath, string targetPath, string appId)
    {
        var link = (IShellLinkW)new ShellLink();
        var persist = (IPersistFile)link;
        try { persist.Load(lnkPath, 0); } catch { }
        link.SetPath(targetPath);
        link.SetDescription("Skripsi - notifikasi alarm");
        var store = (IPropertyStore)link;
        var key = new PropertyKey(PKEY_AppUserModel_ID, 5);
        IntPtr strPtr = Marshal.StringToCoTaskMemUni(appId);
        var pv = new PropVariant();
        pv.vt = VT_LPWSTR;
        pv.ptr = strPtr;
        try
        {
            store.SetValue(ref key, ref pv);
            store.Commit();
        }
        finally { Marshal.FreeCoTaskMem(strPtr); }
        persist.Save(lnkPath, true);
    }
}
'@
Add-Type -TypeDefinition $csharp -Language CSharp
$lnkPath = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Skripsi.lnk"
$target = $env:ALARM_TARGET
$appId = $env:ALARM_APPID
$curId = [ShortcutAppId]::GetAppId($lnkPath)
$curTarget = [ShortcutAppId]::GetTarget($lnkPath)
if ($curId -eq $appId -and $curTarget -eq $target) {
    Write-Output "SKIP"
} else {
    [ShortcutAppId]::SetAppId($lnkPath, $target, $appId)
    Write-Output "OK"
}
'''


def alarm_enabled(args):
    """True bila flag --alarm diberikan (args punya atribut alarm)."""
    return bool(getattr(args, "alarm", False))


def _beep_fallback():
    """Fallback bila toast gagal: bunyi beep beberapa kali (Windows saja)."""
    try:
        import winsound
        for _ in range(5):
            winsound.Beep(880, 400)
            winsound.Beep(660, 400)
    except Exception:
        pass


def _shortcut_path():
    """Path shortcut Start Menu untuk AppID (Windows saja, None bila gagal)."""
    try:
        appdata = os.environ.get("APPDATA", "")
        if not appdata:
            return None
        return os.path.join(appdata, "Microsoft", "Windows", "Start Menu",
                            "Programs", SHORTCUT_NAME)
    except Exception:
        return None


def _marker_path():
    """Path file marker registrasi (di %TEMP%), None bila gagal."""
    try:
        import tempfile
        return os.path.join(tempfile.gettempdir(), _MARKER_FILE)
    except Exception:
        return None


def ensure_app_id_registered(force=False):
    """Pastikan shortcut Start Menu Skripsi.lnk ada dengan AppUserModelID.

    Windows 11 membuang toast WinRT tanpa error kalau AppID tidak
    terdaftar (tidak ada shortcut Start Menu dengan AppUserModelID itu).
    Fungsi ini membuat/memperbaiki shortcut itu lewat PowerShell + C#
    inline (IShellLinkW + IPropertyStore). Idempotent: kalau marker
    cocok dan file shortcut ada, langsung 'skip' tanpa memanggil
    PowerShell; kalau tidak, PowerShell mengecek AppID + target yang
    tersimpan dan hanya menulis ulang bila berbeda.

    Return: 'ok' (baru dibuat/diperbarui), 'skip' (sudah benar),
    'noop' (bukan Windows), 'fail' (gagal; toast tetap dicoba).
    Tidak pernah melempar exception.
    """
    try:
        if os.name != "nt":
            return "noop"
        target = sys.executable or ""
        if not target:
            return "fail"
        lnk = _shortcut_path()
        marker = _marker_path()
        if not force:
            # Cek cepat: marker cocok + file shortcut ada -> sudah terdaftar.
            try:
                if marker and lnk and os.path.isfile(lnk) and os.path.isfile(marker):
                    with open(marker, "r", encoding="utf-8") as f:
                        if f.read().strip() == target + "\n" + APP_ID:
                            return "skip"
            except Exception:
                pass
        env = dict(os.environ)
        env["ALARM_TARGET"] = target
        env["ALARM_APPID"] = APP_ID
        cmd = ["powershell", "-NoProfile", "-NonInteractive",
               "-WindowStyle", "Hidden", "-Command", _PS_REGISTER]
        kwargs = {"timeout": 60,
                  "stdout": subprocess.PIPE,
                  "stderr": subprocess.DEVNULL,
                  "env": env}
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        res = subprocess.run(cmd, **kwargs)
        out = ""
        try:
            out = (res.stdout or b"").decode("utf-8", "replace").strip()
        except Exception:
            pass
        if res.returncode == 0 and out in ("OK", "SKIP"):
            try:
                if marker:
                    with open(marker, "w", encoding="utf-8") as f:
                        f.write(target + "\n" + APP_ID)
            except Exception:
                pass
            return "ok" if out == "OK" else "skip"
        return "fail"
    except Exception:
        return "fail"


def _tone_to_sound(tone):
    """Ubah nama nada (mis. 'Alarm2') jadi ms-winsoundevent untuk toast.

    Nama tidak valid / kosong -> kembali ke nada default (Alarm2).
    Tidak pernah melempar exception.
    """
    try:
        t = (tone or "").strip()
        if t not in _TONE_CHOICES:
            t = DEFAULT_TONE
        return "ms-winsoundevent:Notification.Looping." + t
    except Exception:
        return ALARM_SOUND


def send_alarm(title, message, tone=None):
    """Kirim notifikasi alarm. Return True bila toast terkirim, False bila tidak.

    tone: nama nada alarm ('Alarm', 'Alarm2'..'Alarm10', 'Call',
    'Call2'..'Call10'); None/kosong/tidak valid -> nada default (Alarm2).
    Sebelum mengirim toast, AppID didaftarkan dulu (best effort; kalau
    registrasi gagal, toast tetap dicoba seperti biasa).
    Tidak pernah melempar exception: semua kegagalan ditangkap di dalam
    dan di-fallback ke beep + print.
    """
    title = "" if title is None else str(title)
    message = "" if message is None else str(message)
    try:
        if os.name != "nt":
            # Bukan Windows: tidak ada toast, cukup print.
            print("[ALARM] %s: %s" % (title, message))
            return False
        try:
            ensure_app_id_registered()
        except Exception:
            pass
        try:
            ps = _PS_TOAST.format(
                title=_saxutils.escape(title),
                message=_saxutils.escape(message),
                sound=_tone_to_sound(tone),
                dismiss_label=_saxutils.escape(DISMISS_LABEL),
                app_id=APP_ID,
            )
            cmd = ["powershell", "-NoProfile", "-NonInteractive",
                   "-WindowStyle", "Hidden", "-Command", ps]
            kwargs = {"timeout": 30,
                      "stdout": subprocess.DEVNULL,
                      "stderr": subprocess.DEVNULL}
            # Sembunyikan jendela console PowerShell (Windows saja).
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            subprocess.run(cmd, **kwargs)
            return True
        except Exception:
            # Toast gagal (PowerShell/WinRT bermasalah): beep + print.
            _beep_fallback()
            print("[ALARM] %s: %s" % (title, message))
            return False
    except Exception:
        # Jaring pengaman terakhir: jangan pernah crash pemanggil.
        try:
            print("[ALARM] %s: %s" % (title, message))
        except Exception:
            pass
        return False


if __name__ == "__main__":
    import argparse
    _p = argparse.ArgumentParser(
        description="Tes / registrasi notifikasi alarm Windows.")
    _p.add_argument("--register", action="store_true",
                    help="Daftarkan AppID toast (buat shortcut Start Menu).")
    _p.add_argument("--alarm-tone", default=DEFAULT_TONE,
                    choices=_TONE_CHOICES,
                    help="Nada alarm looping (default: %(default)s).")
    _p.add_argument("title", nargs="?", default="Tes alarm")
    _p.add_argument("message", nargs="?", default="Kalau toast ini muncul + bunyi, alarm jalan.")
    _a = _p.parse_args()
    if _a.register or _a.title == "register":
        print("registrasi AppID:", ensure_app_id_registered(force=True))
    else:
        print("registrasi AppID:", ensure_app_id_registered())
        print("alarm terkirim:", send_alarm(_a.title, _a.message,
                                            tone=_a.alarm_tone))
