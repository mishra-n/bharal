"""Automatic redshifts for the redshifting GUI.

An external engine writes one table per mask, <mask>_spec1D/<mask>_zauto.csv, next to
<mask>_objects.fits. The functions here read it and put its values in the objects table.
There is no Qt in this file, so it can be tested without a display.
"""
import csv
import os
import numpy as np

UNREVIEWED = -1   # human quality of an object nobody has reviewed
ZTOL = 1e-6       # redshifts closer than this are the same redshift

# class names written by the engine -> class strings used by the GUI
CLASSES = {'galaxy': 'galaxy', 'star': 'star', 'quasar': 'quasar', 'qso': 'quasar',
           'hizgal': 'hizgal'}

# columns added at the end of the objects table: name, dtype, default
NEW_COLUMNS = (('quality_auto', 'int', -1),
               ('p_correct', 'float', np.nan),
               ('z_source', 'S10', 'human'))


def sidecar_name(mask):

   return '{}_spec1D/{}_zauto.csv'.format(mask, mask)


def models_name(mask):
   """File with the best-fit model spectrum of every automatic solution, written beside the sidecar"""

   return '{}_spec1D/{}_zauto_models.fits'.format(mask, mask)


def read_models(filename):
   """Best-fit model spectra of the automatic solutions of a mask.

   The file holds a table OBJECTS (row, id, z_1..z_K, class_1..class_K) and the images
   MODEL [n, K, npix] and WEIGHT [n, npix], on each object's own wavelength grid and in its
   own flux units. Returns {row: dict(id, z, model, weight)}, or an empty dict when the file
   is missing or cannot be read (the GUI then fits the model itself).
   """

   if not os.path.isfile(filename):
      return {}

   try:
      from astropy.io import fits
      with fits.open(filename) as hdus:
         objects = hdus['OBJECTS'].data
         model = np.array(hdus['MODEL'].data, dtype=float)
         weight = np.array(hdus['WEIGHT'].data, dtype=float) if 'WEIGHT' in hdus else None
         nsol = model.shape[1]
         out = {}
         for i in range(len(objects)):
            z = np.array([_float(objects['z_{}'.format(k + 1)][i]) for k in range(nsol)])
            out[_int(objects['row'][i])] = dict(id=_text(objects['id'][i]), z=z, model=model[i],
                                                weight=None if weight is None else weight[i])
      return out
   except Exception:
      return {}


def empty_model(model):
   """True when a spectrum's model column holds nothing to draw (never fitted)"""

   m = np.asarray(model, dtype=float)
   good = np.isfinite(m)

   return (not good.any()) or float(np.abs(m[good]).max()) == 0.0


def model_for(models, table, i, z, npix):
   """The engine's model for the object at index i of the objects table at redshift z.

   None when there is no model file, the row or id does not match, no listed solution is at
   that redshift, or the model has another length than the spectrum (then the GUI fits one).
   """

   if not models:
      return None
   entry = models.get(int(table['row'][i]))
   if entry is None or not _same_id(table['id'][i], entry['id']):
      return None
   for k, zk in enumerate(entry['z']):
      if np.isfinite(zk) and abs(zk - z) < ZTOL:
         m = np.asarray(entry['model'][k], dtype=float)
         if len(m) < npix or not np.isfinite(m[:npix]).any():
            return None
         return np.where(np.isfinite(m[:npix]), m[:npix], 0.0)

   return None


def gui_class(name):
   """Class string the GUI uses for an engine class name (None if the name is not known)"""

   return CLASSES.get(_text(name).lower())


def _text(value):

   if value is None or value is np.ma.masked:
      return ''
   if isinstance(value, bytes):
      value = value.decode()
   return str(value).strip()


def _float(value):

   if value is np.ma.masked:
      return np.nan
   try:
      return float(value)
   except (TypeError, ValueError):
      return np.nan


def _int(value, default=-1):

   value = _float(value)
   if np.isfinite(value):
      return int(round(value))
   return default


def read_sidecar(filename):
   """Read <mask>_zauto.csv into a dict keyed by row. Empty dict if there is no such file.

   Each entry has row, id, z_err, quality_auto (2, 1, 0; -1 if not given), p_correct and
   choices: a list of (z, class, weight) with the automatic redshift first and its
   alternatives after it. Lines starting with # are comments, columns not known here are
   ignored and optional columns may be missing or empty.
   """

   sidecar = {}
   if not os.path.isfile(filename):
      return sidecar

   with open(filename, newline='', encoding='utf-8-sig') as f:
      lines = [line for line in f if line.strip() and not line.lstrip().startswith('#')]

   for record in csv.DictReader(lines, skipinitialspace=True):
      record = dict((_text(key), _text(value)) for key, value in record.items()
                    if isinstance(key, str) and isinstance(value, str))
      row = _int(record.get('row'), None)
      z = _float(record.get('z_auto'))
      if row is None or not np.isfinite(z):
         continue

      quality = _int(record.get('quality_auto'))
      entry = dict(row=row, id=record.get('id', ''), z_err=_float(record.get('z_err')),
                   quality_auto=quality if quality in (0, 1, 2) else -1,
                   p_correct=_float(record.get('p_correct')),
                   choices=[(z, gui_class(record.get('class_auto')), _float(record.get('weight_1')))])

      # alternatives z_2, class_2, weight_2, ... ; one that repeats an earlier choice is dropped
      k = 2
      while 'z_{}'.format(k) in record:
         zk = _float(record['z_{}'.format(k)])
         ck = gui_class(record.get('class_{}'.format(k)))
         if np.isfinite(zk) and which_choice(entry, zk, ck) < 0:
            entry['choices'].append((zk, ck, _float(record.get('weight_{}'.format(k)))))
         k += 1

      sidecar[row] = entry

   return sidecar


def _same_id(table_id, sidecar_id):

   if table_id == sidecar_id or sidecar_id == '':
      return True
   return bool(np.isfinite(_float(table_id)) and _float(table_id) == _float(sidecar_id))


def match_table(sidecar, table):
   """Keep the sidecar entries whose row is in the objects table under the same id.

   Returns (entries kept, rows dropped). A dropped row means the sidecar does not describe
   this objects table, so no automatic value is shown or applied for it.
   """

   ids = dict((int(row), _text(id)) for row, id in zip(table['row'], table['id']))
   kept = {}
   dropped = []
   for row in sorted(sidecar):
      if row in ids and _same_id(ids[row], _text(sidecar[row]['id'])):
         kept[row] = sidecar[row]
      else:
         dropped.append(row)

   return kept, dropped


def ensure_columns(table):
   """Add quality_auto, p_correct and z_source at the end of the objects table if absent"""

   added = []
   for name, dtype, default in NEW_COLUMNS:
      if name not in table.colnames:
         table[name] = np.full(len(table), default, dtype=dtype)
         added.append(name)

   return added


def entry_for(sidecar, table, i):
   """Sidecar entry of the object at index i of the objects table (None if it has none)"""

   if not sidecar:
      return None
   return sidecar.get(int(table['row'][i]))


def which_choice(entry, z, classification):
   """Index in entry['choices'] of redshift z with this class (-1 if it is not one of them)"""

   classification = _text(classification)
   for k, (zk, ck, wk) in enumerate(entry['choices']):
      if abs(zk - z) < ZTOL and (ck is None or classification == '' or ck == classification):
         return k

   return -1


def step_choice(entry, z, classification, step):
   """Index of the choice after (step 1) or before (step -1) the one shown now.

   When the redshift shown is not one of the choices, the next one is the automatic
   redshift itself and the previous one is the last alternative.
   """

   k = which_choice(entry, z, classification)
   if k < 0 and step < 0:
      k = 0

   return (k + step) % len(entry['choices'])


def set_choice(table, i, entry, k):
   """Put choice k of an entry (0 automatic redshift, 1.. alternatives) in row i of the table.

   redshift and class take the choice; quality_auto and p_correct always record the engine's
   flag and confidence for its first choice; z_source is 'auto' for k = 0, else 'auto-alt'.
   The human quality column is not written.
   """

   ensure_columns(table)
   z, classification, weight = entry['choices'][k]
   table['redshift'][i] = z
   if classification is not None:
      table['class'][i] = classification
   table['quality_auto'][i] = entry['quality_auto']
   table['p_correct'][i] = entry['p_correct']
   table['z_source'][i] = 'auto' if k == 0 else 'auto-alt'


def apply_auto(table, sidecar):
   """Give every object not yet reviewed (quality -1) its automatic redshift and class.

   Objects a human has reviewed, objects with quality -1 that carry a person's redshift or
   comment (see hand_work), and objects the sidecar lacks, are left as they are.
   Returns the list of table indices that were changed.
   """

   changed = []
   if not sidecar:
      return changed

   ensure_columns(table)
   for i in range(len(table)):
      entry = entry_for(sidecar, table, i)
      if entry is None or int(table['quality'][i]) != UNREVIEWED or hand_work(table, i) or alignment_box(table, i):
         continue
      set_choice(table, i, entry, 0)
      changed.append(i)

   return changed


def alignment_box(table, i):
   """True for an alignment-box object (a bright star through a wide hole): not a science spectrum, so the
   automatic redshift is never put on it."""

   return 'alignbox' in table.colnames and bool(table['alignbox'][i])


def hand_work(table, i):
   """True if row i has quality -1 but shows work by a person that must not be overwritten:
   a redshift that is not the starting 0 and did not come from the automatic path, or a comment.
   (Quality -1 is both "not reviewed" and the 'f' key; a row with neither a redshift nor a
   comment has nothing of a person's to lose.)"""

   source = _text(table['z_source'][i]) if 'z_source' in table.colnames else 'human'
   if source in ('auto', 'auto-alt'):
      return False
   comment = _text(table['comment'][i]).strip().lower() if 'comment' in table.colnames else ''
   return abs(_float(table['redshift'][i])) > ZTOL or comment not in ('', 'none')


def least_confident(table, sidecar, skip=()):
   """Index of the unreviewed object (quality -1) with the lowest p_correct (None if none).

   p_correct comes from the sidecar, or from the table's own column for an object the
   sidecar lacks. Objects without a p_correct, and indices in skip, are not considered.
   """

   best = None
   for i in range(len(table)):
      if i in skip or int(table['quality'][i]) != UNREVIEWED or alignment_box(table, i):
         continue
      entry = entry_for(sidecar, table, i)
      if entry is not None:
         p = entry['p_correct']
      elif 'p_correct' in table.colnames:
         p = _float(table['p_correct'][i])
      else:
         p = np.nan
      if np.isfinite(p) and (best is None or p < best[0]):
         best = (p, i)

   if best is None:
      return None
   return best[1]


def mark_human_edits(table, zref):
   """Set z_source to 'human' where a redshift from the automatic path has been changed.

   zref[i] is the redshift row i had when its z_source was last known to be right (when the
   table was read, or when an automatic value was put in). Returns the number of rows changed.
   """

   n = 0
   if 'z_source' not in table.colnames:
      return n

   for i in range(len(table)):
      if _text(table['z_source'][i]) != 'human' and abs(_float(table['redshift'][i]) - zref[i]) > ZTOL:
         table['z_source'][i] = 'human'
         n += 1

   return n


def summary(entry, shown=-1):
   """One line of text for an entry, e.g.
   auto: z=0.5123 (galaxy) p=0.97 flag 2 | alt: 0.7311 (0.02), 0.1202 (0.01)

   The choice with index shown (the one now in the objects table) goes in square brackets.
   """

   if entry is None:
      return ''

   def number(value, fmt):
      return fmt.format(value) if np.isfinite(value) else '?'

   def mark(k, text):
      return '[{}]'.format(text) if k == shown else text

   z, classification, weight = entry['choices'][0]
   quality = entry['quality_auto']
   text = 'auto: {} ({}) p={} flag {}'.format(mark(0, 'z={:0.4f}'.format(z)), classification or '?',
                                             number(entry['p_correct'], '{:0.2f}'),
                                             quality if quality >= 0 else '?')
   # alternatives with next to no weight are counted, not listed (the one now on the object is always shown)
   listed = [(k, zk, wk) for k, (zk, ck, wk) in enumerate(entry['choices'][1:])
             if k + 1 == shown or not np.isfinite(wk) or wk >= 0.005]
   alts = [mark(k + 1, '{:0.4f} ({})'.format(zk, number(wk, '{:0.2f}'))) for k, zk, wk in listed]
   hidden = len(entry['choices']) - 1 - len(listed)
   if alts:
      text = text + ' | alt: ' + ', '.join(alts)
   if hidden:
      text = text + ' (+{} weaker)'.format(hidden)

   return text


def title(sidecar, table, i):
   """Text added to the plot title for the object at index i ('' if it has no entry)"""

   entry = entry_for(sidecar, table, i)
   if entry is None:
      return ''

   return '   ' + summary(entry, which_choice(entry, _float(table['redshift'][i]), table['class'][i]))


def run_engine(mask, command=None, timeout=3600):
   """Make <mask>_spec1D/<mask>_zauto.csv by running the automatic redshift code.

   The command comes from the environment variable ZAUTO_CMD (for example
   "conda run -n zauto python /path/to/zauto/scripts/zauto_run.py"); it is called as
   <command> <mask>_spec1D --out <mask>_spec1D. Returns True if the sidecar exists
   afterwards, False if no command is set or the run left no file. Nothing else is changed.
   """
   import os
   import shlex
   import subprocess

   command = command if command is not None else os.environ.get('ZAUTO_CMD', '')
   if not command.strip():
      return False
   folder = '{}_spec1D'.format(mask)
   try:
      subprocess.run(shlex.split(command) + [folder, '--out', folder], timeout=timeout, check=False)
   except (OSError, subprocess.SubprocessError) as error:
      print('The automatic redshift command failed: {}'.format(error))
      return False
   return os.path.isfile(sidecar_name(mask))
