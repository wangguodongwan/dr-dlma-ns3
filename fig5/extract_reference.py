"""Recover Fig. 5 from the vector geometry in the supplied IEEE PDF, page 1633."""
from pathlib import Path
import sys
import csv
import hashlib
import pdfplumber

base = Path(__file__).resolve().parent/'reference'
base.mkdir(exist_ok=True)
source = Path(sys.argv[1])
with pdfplumber.open(source) as doc:
    a = doc.pages[8]
    a.crop((21,601,541,743)).to_image(resolution=300).save(base/'fig5-source.png')
    doc.pages[7].crop((280,35,540,149)).to_image(resolution=240).save(base/'table2.png')
    diamonds = sorted({(round((v['x0']+v['x1'])/2,4), round((v['top']+v['bottom'])/2,5))
                       for v in a.curves if v['non_stroking_color']==(1.,0.,0.)
                       and 1.5<v['width']<5 and abs(v['width']-v['height'])<.1
                       and v['top']>600})
    regions = [('a',50.316,176.850,699.578,613.861,1.,11),
               ('b',217.746,343.880,699.272,610.602,1.,11),
               ('c1',389.324,509.780,646.845,613.020,.8,5),
               ('c2',389.324,509.780,696.568,662.743,.8,5)]
    blue = [v for v in a.curves + a.lines if v['stroking_color']==(0.,.74902,1.)
            and v['top']>600 and v['width']>80]
    rows=[]
    for panel,left,right,bottom,upper,ymax,n in regions:
        # Identify nominal x positions. This excludes the legend markers.
        for k in range(n):
            position=left+(right-left)*k/(n-1)
            [(cx,cy)] = [(x,y) for x,y in diamonds if abs(x-position)<.01 and bottom-94.5<y<bottom
                         and (panel!='c2' or y>650)]
            def value(y):
                return round((bottom-y)*ymax/(bottom-upper),4)
            path, = [v for v in blue if abs(v['x0']-left)<.01 and abs(v['top']-cy)<95
                     and (not panel.startswith('c') or abs(v['top']-upper)<10)]
            pts = path['pts']
            yblue = next(y+(yy-y)*(position-x)/(xx-x) for (x,y),(xx,yy) in zip(pts,pts[1:])
                         if x-.002<=position<=xx+.002)
            X={'a':k,'b':0,'c1':2,'c2':1+2*k}[panel]
            q={'a':0,'b':k,'c1':1+2*k,'c2':1}[panel]/10
            rows.append([panel,X,q,value(cy),value(yblue),cx,cy])
    assert len(rows)==32
    with (base/'paper.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['panel','x','q','paper_total','paper_optimal','pdf_x_pt','pdf_y_from_top_pt'])
        writer.writerows(rows)
    (base/'source.sha256').write_text(hashlib.sha256(source.read_bytes()).hexdigest()+'  '+source.name+chr(10))