COT = {5, 9, 14, 30}
PAD = {22, 29}
TRANSFER = {15, 18, 19, 20, 21, 22, 30}


def cast(key, scene_state, setup, persona):
    if key is None:
        if persona and persona.get('id') == 'mother':
            raise ValueError('Missing nursery service binding')
        return None
    if key not in {f'D06-{n:02d}' for n in range(1, 31)} or not persona or persona.get('id') != 'mother':
        raise ValueError('Invalid nursery beneficiary')
    n = int(key[-2:])
    if n == 22:
        required = ('changing_pacifier', 'pass-the-pacifier')
    else:
        start = ('standing' if n in (1, 14, 26) else 'changing_rx' if n == 29 else
                 'glider_rx' if n in TRANSFER else 'glider')
        required = ('nursery_' + start,) * 2
    if (scene_state, setup) != required:
        raise ValueError('Wrong opening for requested service')
    return {'mother', 'baby'} if n in COT | PAD else {'mother'}
