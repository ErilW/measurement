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
  - Bunyi alarm terikat ke toast: menekan tombol "Matikan Alarm" atau
    tombol X di toast menghentikan bunyi (toast di-dismiss).
  - Dijalankan lewat PowerShell tersembunyi (tanpa jendela console baru).

Di luar Windows (mis. Linux di VM): hanya print judul + pesan ke console,
return False, tidak pernah crash.

Fungsi ini TIDAK PERNAH melempar exception ke pemanggil: semua kegagalan
ditangkap di dalam, fallback ke bunyi beep (winsound) + print, lalu
return False.

Batasan jujur (jangan dijanjikan lebih dari ini):
  - Kalau laptop dalam sleep S3 penuh, tidak ada kode yang jalan, jadi
    alarm baru bunyi setelah laptop bangun dan script selesai. Kalau
    layar mati/terkunci tapi laptop tetap nyala, toast + bunyi tetap jalan.
  - Tombol "Matikan Alarm" mungkin tidak menjalankan aplikasi apa pun
    karena tidak ada aplikasi terdaftar untuk AppID toast ini, tapi
    menutup (dismiss) toast tetap menghentikan bunyi looping.

Test cepat di laptop Eril (Windows):
  python alarm_notify.py "Tes alarm" "Kalau toast ini muncul + bunyi, alarm jalan."
"""

import os
import subprocess
import sys
import xml.sax.saxutils as _saxutils

APP_ID = "Skripsi"
ALARM_SOUND = "ms-winsoundevent:Notification.Looping.Alarm"
DISMISS_LABEL = "Matikan Alarm"

# PowerShell yang menampilkan toast WinRT. {title} dan {message} sudah
# di-escape XML oleh pemanggil. Heredoc @"..."@ dipakai supaya kutip di
# dalam XML tidak bentrok dengan string PowerShell.
_PS_TOAST = r'''
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom, ContentType = WindowsRuntime] | Out-Null
$xmlText = @"
<toast>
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


def send_alarm(title, message):
    """Kirim notifikasi alarm. Return True bila toast terkirim, False bila tidak.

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
            ps = _PS_TOAST.format(
                title=_saxutils.escape(title),
                message=_saxutils.escape(message),
                sound=ALARM_SOUND,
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
    _t = sys.argv[1] if len(sys.argv) > 1 else "Tes alarm"
    _m = sys.argv[2] if len(sys.argv) > 2 else "Kalau toast ini muncul + bunyi, alarm jalan."
    print("alarm terkirim:", send_alarm(_t, _m))
