"""CSV output shared by the experiment reports."""
import csv
import numpy as np


def write_rows(path, rows, digits=8):
    if not rows:
        raise ValueError(f'Empty table: {path}')
    with path.open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key:round(float(value),digits) if isinstance(value,(float,np.floating))
                             else value for key,value in row.items()})