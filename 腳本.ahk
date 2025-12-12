isRunning := false

; F9 開始
F9::{
    global isRunning
    isRunning := true
    Loop {
        if !isRunning
            break
        Work()
    }
}

; F10 停止
F10::{
    global isRunning
    isRunning := false
}

DoWork() {

    Click(45, 40)	;點擊開始
    Sleep(1280)		;資料採集時間 (1.28 second)
    Click(45, 40)
    Click(1768, 188)
    Send("^a")		;全選資料
    Send("^l")		;複製波形資料
    ;Sleep(100)		;複製資料所需時閐 (0.1 second)  可調整

    FilePath := "\\Thinkbook14gen4\bci\1.txt"

    OldText := FileRead(FilePath, "UTF-8")
    OldLines := StrSplit(OldText, "`n")
    ;Header := OldLines[1]
    OldLines.RemoveAt(1)
    OldLines.RemoveAt(OldLines.Length-1)	;刪掉原本txt最後一行空白

    ;SamplePerSec := 500
    KeepCount := (OldLines.Length+1)/2	;每次測量資料數量都不一樣!

    if (OldLines.Length > KeepCount) {
        while (OldLines.Length > KeepCount)
            OldLines.RemoveAt(1)
    }

    ClipText := A_Clipboard
    ClipLines := StrSplit(ClipText, "`n")
    ClipLines.RemoveAt(1)
    ClipLines.RemoveAt(ClipLines.Length-1)

    NewText := OldLines[1]
    OldLines.RemoveAt(1) 
    for line in OldLines
        NewText .= "`n" . line

    NewText .= ClipLines[1]
    ClipLines.RemoveAt(1) 
    for line in ClipLines
        NewText .= "`n" . line

    File := FileOpen(FilePath, "w", "UTF-8")
    File.Write(NewText)
    File.Close()

    Send("!e")
    Send("a")
}

Work() {

    	Click(45, 40)		;點擊開始
    	Sleep(2300)		;資料採集時間 (2.3 second)
   	Click(45, 40)
    	Click(1768, 188)
    	Send("^a")		;全選資料
    	Send("^l")		;複製波形資料
    	Sleep(500)		;複製資料所需時閐 (0.5 second)  可調整

	ClipText := A_Clipboard
    	ClipLines := StrSplit(ClipText, "`n")
    	ClipLines.RemoveAt(1)
	ClipLines.RemoveAt(ClipLines.Length-1)

	NewText := ClipLines[1]
	ClipLines.RemoveAt(1) 
	for line in ClipLines
		NewText .= "`n" . line

	FilePath := "\\Thinkbook14gen4\bci\1.txt"
	File := FileOpen(FilePath, "w", "UTF-8")
	File.Write(NewText)
    	File.Close()
	;寫完後都會有一行空白
	
	Send("!e")
    	Send("a")
}



; ctrl 建立初始四秒資料
^Ctrl::{
	Click(45, 40)		;點擊開始
    	Sleep(2300)		;資料採集時間 (2.3 second)
   	Click(45, 40)
    	Click(1768, 188)
    	Send("^a")		;全選資料
    	Send("^l")		;複製波形資料
    	Sleep(500)		;複製資料所需時閐 (0.5 second)  可調整

	ClipText := A_Clipboard
    	ClipLines := StrSplit(ClipText, "`n")
    	ClipLines.RemoveAt(1)
	ClipLines.RemoveAt(ClipLines.Length-1)

	NewText := ClipLines[1]
	ClipLines.RemoveAt(1) 
	for line in ClipLines
		NewText .= "`n" . line

	FilePath := "\\Thinkbook14gen4\bci\1.txt"
	File := FileOpen(FilePath, "w", "UTF-8")
	File.Write(NewText)
    	File.Close()
	;寫完後都會有一行空白
	
	Send("!e")
    	Send("a")	
}

