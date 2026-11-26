"""Portable manifest paths and training-only sample validation."""
from pathlib import Path
import re

# EditMGT text-editing-v1 filter, including original and translated instructions.
TEXT_EDIT_PATTERN = re.compile('\\b(?:texts?|lettering|words?|inscriptions?|captions?|subtitles?|slogans?|fonts?|typography|typographic|calligraphy|handwriting|watermarks?|letters)\\b|\\b(?:write|rewrite|reword|rephrase|typeset|spell)\\b|\\bletter\\s+(?:[\\"\'“‘][^\\"\'”’]+[\\"\'”’]|[a-z](?![a-z]))|\\b(?:reads?|says?)\\s+[\\"\'“‘]|文字|文本|字样|字体|字母|汉字|标语|字幕|题字|题词|书法|手写|水印|拼写|写上|写着|写有|写成|书写', re.I)


def resolve_path(value, root):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(root)/path


def training_record(item):
    splits = [str(item[key]).lower() for key in ('split','upstream_split') if key in item]
    if not splits or any(split != 'train' for split in splits):
        raise ValueError(f'Only explicit, consistent train splits are accepted, got {splits!r}')
    instruction = item.get('instruction_en') or item.get('instruction')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('missing instruction')
    dataset = item.get('dataset_name', item.get('dataset', 'binary')).lower().replace('-', '')
    if dataset in ('interedit','maskedit'):
        if not re.search('[A-Za-z]', instruction) or re.search(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]', instruction):
            raise ValueError('English translation is required')
    if dataset == 'interedit':
        kind = re.sub(r'[\s_-]+','',str(item.get('edit_type',''))).lower()
        prompts = instruction+' '+str(item.get('instruction_original',''))
        if kind in ('text','textedit','textediting','文字编辑','文本编辑') or TEXT_EDIT_PATTERN.search(prompts):
            raise ValueError('Inter-Edit text editing is excluded')
    if dataset == 'maskedit' and str(item.get('content_language','')).lower().startswith(('zh','chinese','cn','中文')):
        raise ValueError('Chinese MaskEdit content is excluded')
    return instruction.strip().replace('[MASK_AREA]', 'the masked area')
