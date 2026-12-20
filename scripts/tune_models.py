import argparse
from turkey_project import train,evaluate
if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['tune','evaluate'],required=True)
    a=p.parse_args();(train if a.phase=='tune' else evaluate)()
