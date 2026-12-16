"""Start the local Django preview with Python autoreload."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    from django.core.management import execute_from_command_line

    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'settings')
    if os.environ.get('RUN_MAIN') != 'true':
        print(f'Open http://127.0.0.1:{args.port}/ in your browser.', flush=True)
        execute_from_command_line(['manage.py', 'migrate', '--noinput', '--skip-checks'])
    execute_from_command_line(['manage.py', 'runserver', f'127.0.0.1:{args.port}'])


if __name__ == '__main__':
    main()
