"""Build the Windows x64 app and per-user installer with the .NET Framework compiler."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

ROOT = common.ROOT
BUILD = ROOT/'local_data'/'win-build'
CSC = Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
SDK = 'microsoft.web.webview2.1.0.4402.50.nupkg'
SDK_SHA256 = 'ce932a5fc2e49a050839434eec3d31f8ff0b7cb8e2ffcc79cb541b256f4b1f2b'
VERSION = common.version()
NAME = f'RC-Track-Studio-{VERSION}-Windows-x64'
OUTPUT = BUILD.parent / 'builds' / f'v{VERSION}'
AI_PACK = BUILD.parent / 'RC-Track-Studio-0.3.0-AI.zip'
ASSEMBLIES = ['Microsoft.Web.WebView2.Core.dll', 'Microsoft.Web.WebView2.WinForms.dll']
DLLS = ['WebView2Loader.dll', *ASSEMBLIES]
TOP = ['RCTrackStudio.exe', *DLLS, 'LICENSE', 'WebView2-LICENSE.txt', 'WebView2-NOTICE.txt', 'Getting started.txt']


def icon():
    # Rasterize the three racing stripes in the Studio header at Windows icon sizes.
    im = Image.new('RGBA', (512,512))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((3,3,508,508), radius=96, fill='#171E28', outline='#303C4C', width=8)
    for shape in [[(45,385),(156,127),(227,127),(116,385)],
                  [(159,385),(270,127),(341,127),(230,385)],
                  [(273,385),(345,215),(416,215),(344,385)],
                  [(356,189),(383,127),(454,127),(427,189)]]:
        draw.polygon(shape, fill='#8DB9FF')
    im.save(BUILD/'Studio.ico',format='ICO',sizes=[(s,s) for s in (16,20,24,32,40,48,64,128,256)])


def compile_exe(source, output, refs, extra=()):
    shared = ['System.dll','System.Core.dll','System.Drawing.dll','System.Windows.Forms.dll']
    args = [str(CSC), '/nologo', '/optimize+', '/target:winexe', '/platform:x64', '/codepage:65001',
            '/win32icon:'+str(BUILD/'Studio.ico'), '/out:'+str(output)]
    args += ['/reference:'+str(r) for r in [*shared, *refs]]
    args.append('/resource:'+str(HERE/'legacy-installs.txt')+',legacy.installs')
    subprocess.run([*args,*extra,str(HERE/source),str(HERE/'Upgrade.cs')],check=True,cwd=BUILD)


def build_app(pkg):
    if hashlib.sha256(pkg.read_bytes()).hexdigest() != SDK_SHA256:
        raise ValueError('Check the Microsoft WebView2 version and package digest.')
    with zipfile.ZipFile(pkg) as z:
        for item in ASSEMBLIES:
            (BUILD/item).write_bytes(z.read('lib/net462/'+item))
        (BUILD/DLLS[0]).write_bytes(z.read('runtimes/win-x64/native/'+DLLS[0]))
        for notice in ('LICENSE.txt','NOTICE.txt'):
            (BUILD/('WebView2-'+notice)).write_bytes(z.read(notice))
    icon()
    compile_exe('StudioApp.cs',BUILD/'RCTrackStudio.exe',[BUILD/p for p in ASSEMBLIES])
    shutil.copyfile(ROOT/'LICENSE',BUILD/'LICENSE')
    (BUILD/'Getting started.txt').write_text(common.guide('windows'),encoding='utf8')
    app = BUILD/'app'
    files = common.stage_engine(app)
    py = BUILD/'python'
    env = {k:v for k,v in os.environ.items() if k.upper() in ('TEMP','TMP','WINDIR','SYSTEMROOT','SYSTEMDRIVE','COMSPEC')}
    env['PATH']=str(Path(os.environ['WINDIR'])/'System32')
    subprocess.run([str(py/'python.exe'),'-I','-B','-X','utf8',str(app/'entry.py'),'--check'],
                   cwd=BUILD,env=env,check=True,timeout=60)
    return files


def hash_pack():
    with AI_PACK.open('rb') as handle:
        (BUILD/'ai.sha256').write_text(hashlib.file_digest(handle, 'sha256').hexdigest(), encoding='ascii')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk',type=Path,default=Path.home()/'Downloads'/SDK)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--skip-runtime',action='store_true')
    parser.add_argument('--skip-web',action='store_true')
    parser.add_argument('--stage-only',action='store_true')
    parser.add_argument('--cache-runtime',action='store_true', help='Reuse verified compressed runtime files')
    opts=parser.parse_args()
    common.check_versions()
    BUILD.mkdir(exist_ok=True,parents=True)
    with_ai = AI_PACK.is_file()
    with ThreadPoolExecutor(max_workers=3) as pool:
        steps = []
        if not opts.skip_runtime:
            steps.append(pool.submit(subprocess.run, [sys.executable,'-I','-B',str(HERE/'package_runtime.py')], check=True))
        if not opts.skip_web:
            steps.append(pool.submit(subprocess.run, ['npm.cmd','run','build'], cwd=ROOT/'frontend', check=True))
        if not opts.stage_only and with_ai:
            steps.append(pool.submit(hash_pack))
        for step in steps:
            step.result()
    sys.path.insert(0,str(HERE))
    import package_onnx
    files = package_onnx.stage()
    files.extend(build_app(opts.sdk))
    if opts.stage_only:
        return
    files.extend(BUILD/p for p in TOP)
    files.extend(p for p in (BUILD/'python').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    output = opts.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    package = output/(NAME+'.zip')
    from payload import write_payload
    write_payload(BUILD, files, package, BUILD/'runtime.zip' if opts.cache_runtime else None)
    installer=output/(NAME+'-Setup.exe')
    resources = ['/resource:'+str(package)+',studio.zip']
    if with_ai:
        checksum = BUILD / 'ai.sha256'
        resources.append('/resource:'+str(checksum)+',ai.sha256')
    compile_exe('Setup.cs',installer,['System.IO.Compression.dll'],resources)
    print('Windows setup', installer, installer.stat().st_size, 'bytes')


if __name__=='__main__':
    main()
