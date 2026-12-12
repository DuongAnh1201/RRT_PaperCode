import csv

with open('rrt_results_maze2.csv', newline='') as f:
    reader = csv.reader(f)
    header = next(reader)
    ncols = len(header)
    print(f"Header has {ncols} columns")
    
    for i, row in enumerate(reader, start=2):
        if len(row) != ncols:
            print(f"Line {i}: {len(row)} fields")
            print(row)
            print()