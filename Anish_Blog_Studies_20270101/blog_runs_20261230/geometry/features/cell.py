"""Run the original harness with a separate whitelist and separate destinations."""
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'behavior'))
import protocol
protocol.ARMS=('sign31','rotate31')
import guard
guard.RESULTS=D/'results'
import run
if __name__=='__main__':run.main()
