"""Create checked interim and final local handovers as the L40S results arrive."""
import sys,time,shutil
from pathlib import Path
from handover29 import ROOT,DEFAULT,run
sys.path.insert(0,str(ROOT/'course345'/'study'))
from summary29 import main,STAGE,read

def finish():
    end=time.monotonic()+6*3600
    previous=None
    while time.monotonic()<end:
        try:
            reports=list(STAGE.glob('*/results.json'))
            hybrid=(STAGE.parent/'hybrid29/audit.json').exists()
            done=(STAGE/'comparisons.json').exists() and hybrid and len(reports)==5
            hashes=read(STAGE/'weight_hashes.json')
            active=(len(reports),hybrid,done)
            if active!=previous and all((STAGE/p).exists() for p in hashes):
                main(strict=done)
                run(DEFAULT)
                pages=[ROOT/'ANTIGRAVITY_29.md',STAGE/'测试汇总.md',STAGE/'进度.md',ROOT/'course345/docs/老师沟通五点.md']
                augmented=STAGE.parent/'aug29/增强结果.md'
                if augmented.exists():pages.append(augmented)
                policy=augmented.parent/'policy/自主停止与扰动.md'
                if policy.exists():pages.append(policy)
                for src in pages:
                    body=src.read_text(encoding='utf8')
                    body=body.replace('course345/outputs/aug29/policy/自主停止与扰动.md','自主停止与扰动.md')
                    body=body.replace('../aug29/增强结果.md','增强结果.md').replace('course345/outputs/aug29/增强结果.md','增强结果.md')
                    body=body.replace('../../docs/aug29.md','ANTIGRAVITY_29.md').replace('../stroke29/测试汇总.md','测试汇总.md')
                    body=body.replace('../../docs/stroke29.md','ANTIGRAVITY_29.md')
                    if src.name=='老师沟通五点.md':
                        body=body.replace('../outputs/stroke29/','').replace('../../docs/stroke29.md','stroke29.md').replace('(stroke29.md)','(ANTIGRAVITY_29.md)')
                    if src.name=='进度.md':
                        body=body.replace('../../docs/stroke29.md','ANTIGRAVITY_29.md')
                    if src.name=='ANTIGRAVITY_29.md':
                        body=body.replace('course345/docs/老师沟通五点.md','老师沟通五点.md').replace('course345/outputs/stroke29/测试汇总.md','测试汇总.md').replace('course345/outputs/stroke29/进度.md','进度.md')
                        body='完整链接请在解压后从压缩包内的 ANTIGRAVITY_29.md 打开。\n\n'+body
                    (DEFAULT/src.name).write_text(body,encoding='utf8')
                shutil.copy2(STAGE/'对照总表.csv',DEFAULT/'对照总表.csv')
                previous=active
                print(time.ctime(),active,flush=True)
                if done:return
        except Exception as error:
            print(time.ctime(),repr(error),flush=True)
        time.sleep(45)
    raise SystemExit('Check unfinished L40S reports before using interim archive.')

if __name__=='__main__':finish()
