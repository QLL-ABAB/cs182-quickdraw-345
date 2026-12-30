"""Decompose the validation-only policy disagreement at identical cost."""
from audit32 import O, put, np
def main():
    out=['# 同样多看一笔，两种策略选中了哪些不同的图？','',
        '仅使用 3,450 张验证原画，每张有 8 个首笔编辑。每种编辑各自排队，仍在画的每 64 张有一半能多看一笔。下表按编辑版计次数，排除双方都等或都不等的图。净增为纠正数减改错数。','',
        '已看上限|和分差对比的策略|各自独选|策略纠正|策略改错|分差纠正|分差改错|净增之差','---|---|---|---|---|---|---|---']
    with np.load(O/'priority37'/'validation.npz') as z, np.load(O/'rule37'/'validation.npz') as b:
        for key in ('ids','n','y','h1','h2','h3','h4','h5'):assert np.array_equal(z[key],b[key])
        for t in (1,2,3,4):
            y=z[f'h{t}'][:,1:];u=z[f'h{t+1}'][:,1:]
            for k,title in [('wait','普通等待'),('ce','联合重训'),('paired','风险等待')]:
                w=z[f'{k}_{t}'][:,1:];g=b[f'gap_{t}'][:,1:]
                assert ((w&~g).sum(0)==(g&~w).sum(0)).all()
                x,r=[(int((m&~y&u).sum()),int((m&y&~u).sum())) for m in (w&~g,g&~w)]
                out.append(f'{t}|{title}|{(w&~g).sum()}|{x[0]}|{x[1]}|{r[0]}|{r[1]}|{x[0]-x[1]-r[0]+r[1]:+d}')
    out+=['','两笔时普通等待少改错 30 次，也少纠正 86 次，净少答对 56 次。第一笔和第四笔的侧重点不同。这个分解只描述验证组，不把某次本来会改错当成可预知信号。']
    put(O/'round38'/'分配分歧.md','\n'.join(out)+'\n')
if __name__=='__main__':main()
