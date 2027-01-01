from base import *
# Imports draw sections in the order in which they are presented.
if '--final' in sys.argv or '--check' in sys.argv:import overview
import context
import reward
import flip,causal,rating,contrast,evidence,framing,game
import appx
if '--final' in sys.argv or '--check' in sys.argv:import g_results,power
import mechanism
if '--final' in sys.argv or '--check' in sys.argv or '--gpu' in sys.argv:import match_results,projection
if '--final' in sys.argv or '--check' in sys.argv:import notes
finish()
