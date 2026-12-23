import argparse
import cProfile
import importlib
import os
import traceback

import accesskit

parser = argparse.ArgumentParser(
    prog='imglu',
    description='Imglu ui runner')
parser.add_argument('program')
parser.add_argument('--debug', '-d', action='store_true')
args = parser.parse_args()

ui = importlib.import_module(args.program.removesuffix('.py'))
path = './' + args.program
gui, *rest = ui.setup()

last_modified = os.path.getmtime(path)
error = False

adapter = accesskit.unix.Adapter(gui.accessibility, gui.a11y_action, lambda: None)

last_a11y = 0

while not gui.should_window_close():
    gui.poll_events()
    gui.clear_screen()

    a11y = gui.accessibility(last_a11y % 100 == 0)

    if not error:
        try:
            if args.debug:
                with cProfile.Profile() as pr:
                    ui.draw(gui, *rest)
                pr.print_stats('cumulative')
            else:
                ui.draw(gui, *rest)
        except Exception:
            print(traceback.format_exc())
            error = True

    if last_a11y % 100 == 0:
        adapter.update_if_active(lambda: a11y)
    else:
        adapter.update_if_active(lambda: accesskit.TreeUpdate(gui.a11y_focus))
    last_a11y += 1
    
    current_modified = os.path.getmtime(path)
    if current_modified != last_modified:
        last_modified = current_modified
        try:
            importlib.reload(ui)
            error = False
        except Exception as e:
            error = True
    
    gui.swap_buffers()

ui.cleanup(gui, *rest)
gui.close()
