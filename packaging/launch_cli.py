import multiprocessing
import sys

multiprocessing.freeze_support()          # batch tracking's worker processes start this exe again

from stereotrack.cli import main

sys.exit(main())
