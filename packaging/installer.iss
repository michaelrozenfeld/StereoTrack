; Inno Setup script: builds StereoTrack-Setup-<version>.exe from dist\StereoTrack
; Run via packaging\build.ps1 (needs Inno Setup 6: winget install JRSoftware.InnoSetup)
#define AppName "StereoTrack"
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6B7C2F1E-4D3A-4E8B-9A51-5C2D7F0E9B13}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=LE-RRO
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\StereoTrack.exe
OutputDir=..\dist
OutputBaseFilename=StereoTrack-Setup-{#AppVersion}
SetupIconFile=stereotrack.ico
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
ChangesAssociations=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"
Name: "assoc"; Description: "Open .stproj project files with StereoTrack"; GroupDescription: "File types:"

[Files]
Source: "..\dist\StereoTrack\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\StereoTrack.exe"
Name: "{group}\{#AppName} user guide"; Filename: "{app}\_internal\docs\USER_GUIDE.html"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\StereoTrack.exe"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.stproj"; ValueType: string; ValueName: ""; ValueData: "StereoTrack.Project"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\StereoTrack.Project"; ValueType: string; ValueName: ""; ValueData: "StereoTrack project"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\StereoTrack.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\StereoTrack.exe,0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\StereoTrack.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\StereoTrack.exe"" ""%1"""; Tasks: assoc

[Run]
Filename: "{app}\StereoTrack.exe"; Description: "Start StereoTrack"; Flags: nowait postinstall skipifsilent
